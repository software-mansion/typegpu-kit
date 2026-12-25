import type * as cameras from '../cameras.ts';
import type { Frame } from '../frames.ts';
import type { AnyPart } from '../bindings.ts';
import type { Produces } from '../inject.ts';
import type { Drawn } from '../passes.ts';
import * as pipelines from '../pipelines.ts';
import * as profiler from '../profiler.ts';
import type { RowId, Table } from '../table.ts';
import type { Depth, SizeSource } from '../targets.ts';
import { d, std, tgpu, type TgpuCommandEncoder, type TgpuRoot } from 'typegpu';
import { mat4 } from 'wgpu-matrix';
import type { Normal } from './screen.ts';
import type { AreaLight } from './areaLights.ts';
import { createAreaSmooth } from './areaSmooth.ts';
import { castingLights, NO_SLOT, type Placing, type ShadowPasses } from './shadow.ts';

export interface AreaShadowOptions {
  /** Supplies the camera that drew `depth`, which must keep its previous view. */
  readonly camera: cameras.View;
  /**
   * Supplies a sampled depth texture of the opaque scene, drawn before shading. `record` reads it on
   * every call.
   */
  readonly depth: Produces<Depth> & { readonly region?: SizeSource };
  /**
   * Supplies the texture written by the `ao.normal` output in the same pass as `depth`. `record`
   * reads it on every call. Pixels without a normal take one from the depth around them.
   */
  readonly normal: Produces<Normal>;
  /**
   * Sets how many lights can cast a shadow at once. Each takes four layers of the map, one for each
   * part of its panel. Default 1.
   */
  readonly count?: 1 | 2 | 3 | 4;
  /** Sets the width and height of each layer in texels, of 4 bytes each. Default 1024. */
  readonly size?: number;
  /**
   * Gives each light four more layers for its back, so a two-sided light casts shadows both ways.
   * Default false, and what lies behind a two-sided light is unshadowed.
   */
  readonly twoSided?: boolean;
  /**
   * Controls whether `record` draws the shadows in the current frame. When false, it records no
   * pass and shading treats every point as lit. The textures and pipelines stay allocated. Default
   * always.
   * @cpu
   */
  readonly enabled?: () => boolean;
}

/** Chooses the lights that draw this frame, for `prepare` or `record`. */
export interface AreaShadowPrepareOptions {
  /**
   * Chooses which cast lights draw their layers this frame. A light it skips keeps the layers it
   * drew last, so a still light over still casters can skip until something it sees moves. A
   * light still draws when it gains a shadow, when its row moves, turns, changes size or range,
   * and after a frame with `enabled` false. Default every light.
   * @cpu
   */
  readonly redraw?: (light: RowId) => boolean;
}

/** Configures one frame's `record`. */
export interface AreaShadowRecordOptions extends profiler.Timed, AreaShadowPrepareOptions {}

/**
 * The shadows of the area lights that `cast` picks. Use `areas.shadow.add(renderer)` to build
 * caster pipelines, `record` to draw the shadows each frame, and share it with the passes that
 * shade. A shadow is sharp where an object meets the surface and softens with distance, more for a
 * larger light and along its longer side.
 */
export interface AreaShadow extends Omit<ShadowPasses, 'inject'> {
  /** Gives the number of shadows. */
  readonly count: number;
  /** Gives the width and height of each layer of the map in texels. */
  readonly size: number;
  /** Holds what shading reads. Share it with the passes that shade. */
  readonly part: AnyPart;
  /**
   * Gives a shadow to each light in `lights`, ids in the table, at most `count`. A light that
   * already casts keeps its shadow, a light left out frees its own, and a new one takes a free
   * shadow, so casting the same lights again writes nothing. Throws for more lights than `count`.
   */
  cast(lights: readonly RowId[]): void;
  /**
   * Chooses the layers that draw this frame before `renderer.cull`, which then culls only those.
   * The next `record` draws exactly these and ignores its own `redraw`. Call it after `cast`, in
   * the frame that records. Without it, culling covers every layer.
   */
  prepare(options?: AreaShadowPrepareOptions): void;
  /**
   * Places each shadow at its light from the table's CPU rows, draws the layers of each light that
   * `redraw` picks with the casters built by `add`, a depth pass per layer, then sends rays from
   * each pixel to each panel and smooths what they find, in three passes. Call it after the pass
   * that draws `depth` and `normal`, before the passes that shade.
   */
  record(
    frame: Frame | TgpuCommandEncoder,
    casters: Drawn | readonly Drawn[],
    options?: AreaShadowRecordOptions,
  ): void;
}

/**
 * Places one area light's shadow. The panel's frame has X along `right`, Y along `up` and Z towards
 * what it lights, from its centre.
 */
const PanelShadow = /* @__PURE__ */ d.struct({
  toPanel: d.mat4x4f,
  /** Holds half the width and height of each part of the panel. */
  half: d.vec2f,
  /** Holds how many parts the panel splits into along its width and height. */
  grid: d.vec2f,
  /** Holds how far behind the panel the map's eye sits, which is also its near distance. */
  back: d.f32,
  /** Holds the map's far distance from its eye. */
  far: d.f32,
  /** Holds how far the panel's light reaches. */
  range: d.f32,
  slot: d.u32,
  /** Holds 2 for a light that also shadows behind itself. */
  faces: d.u32,
});
const FACES = /* @__PURE__ */ d.memoryLayoutOf(PanelShadow, (shadow) => shadow.faces).offset / 4;

/**
 * Splits each panel into this many parts with a map each, seen from behind the part's own middle.
 * An object hidden behind another in one map shows in the rest.
 */
const PARTS = 4;
/** Each step along a ray goes this many times as far as the one before. */
const PACE = 1.5;
/**
 * Takes what the map sees to be solid for this share of the way past each step, since a map holds no
 * thickness. Less lets light through thick casters, and more hides light that passes behind them.
 */
const THICK = 0.45;
/** The shortest step, as a share of the way to the panel. */
const SHORTEST = 1 / 512;
/**
 * The angle that each map sees, about 137°. A wider map reaches more of the ground beside an upright
 * panel with fewer texels for each part.
 */
const ANGLE = 2.4;
const TANGENT = Math.tan(ANGLE / 2);

/**
 * Steps of a low-discrepancy sequence, where each fills the largest gap left, in whole 32-bit turns
 * so they stay exact however far the sequence goes: two for the part and the place on it, one each
 * for the steps and the last toss.
 */
const TURN = 2 ** 32;
const whole = (step: number) => Math.round(step * TURN);
const SPOT_X = whole(0.7548776662466927);
const SPOT_Y = whole(0.5698402909980532);
const PACED = whole(0.8191725133961645);
const TOSSED = whole(0.8566748838545029);

/** Picks one of two by their weights, and returns the number stretched back to 0–1 and the pick. */
const split = (first: number, second: number, number: number) => {
  'use gpu';
  const share = first / std.max(first + second, 1e-20);
  if (number < share) return d.vec2f(number / share, 0);
  return d.vec2f((number - share) / std.max(1 - share, 1e-6), 1);
};

/** Creates the area lights' shadows, and the functions that read them. */
export function createAreaShadow(
  root: TgpuRoot,
  options: AreaShadowOptions,
  table: Table<typeof AreaLight>,
) {
  const { count = 1, size = 1024, enabled = () => true } = options;
  const faces = options.twoSided ? 2 : 1;
  const maps = faces * PARTS;
  if (![1, 2, 3, 4].includes(count)) {
    throw new RangeError(`Area lights have 1 to 4 shadows, got a count of ${count}.`);
  }
  type Id = RowId<typeof AreaLight>;
  const { position, right, up, range, twoSided } = table.fields;
  const center = d.vec3f();
  const across = d.vec3f();
  const along = d.vec3f();
  const matrix = new Float32Array(16);
  const projection = new Float32Array(16);

  const place = (id: RowId, at: number, first: number, { floats, words, views }: Placing) => {
    position.get(id as Id, center);
    right.get(id as Id, across);
    up.get(id as Id, along);
    const reach = range.get(id as Id);
    const width = std.length(across);
    const height = std.length(along);
    if (!(width > 0 && height > 0 && reach > 0 && reach < Infinity)) return 0;

    const x = std.normalize(across);
    const y = std.normalize(along);
    const z = std.cross(x, y);
    /** Writes the matrix into a frame at `from`, turned half round Y for a `side` of -1. */
    const into = (side: number, from: d.v3f) => {
      matrix.set([...x.mul(side), 0, ...y, 0, ...z.mul(side), 0, ...from, 1]);
      return mat4.inverse(matrix, matrix);
    };
    const grid = width > height * 2 ? [4, 1] : height > width * 2 ? [1, 4] : [2, 2];
    const half = [width / grid[0], height / grid[1]];
    // From behind the panel, a map sees everything in front of its part's whole face
    const back = Math.max(half[0], half[1]) / TANGENT;
    const far = back + reach + Math.hypot(width, height);
    mat4.perspective(ANGLE, 1, back, far, projection);

    const used = faces === 2 && twoSided.get(id as Id) === 1 ? 2 : 1;
    for (let m = 0; m < used * PARTS; m++) {
      const turn = m < PARTS ? 1 : -1;
      const part = m % PARTS;
      const partX = ((part % grid[0]) * 2 + 1 - grid[0]) * half[0];
      const partY = (Math.floor(part / grid[0]) * 2 + 1 - grid[1]) * half[1];
      const middle = center.add(x.mul(partX)).add(y.mul(partY));
      // A camera looks along its own -Z
      views.write(first + m, into(-turn, middle.sub(z.mul(back * turn))), projection);
    }

    // In the order of `PanelShadow`, which packs its fields without a gap
    floats.set([...into(1, center), ...half, ...grid, back, far, reach], at);
    words[at + FACES] = used;
    return used * PARTS;
  };

  const {
    uniform,
    faces: used,
    layered,
    handle,
  } = castingLights(root, {
    count,
    faces: maps,
    Shadow: PanelShadow,
    lights: { has: (id) => table.has(id as Id), slotOf: (id) => table.slotOf(id as Id) },
    size,
    format: 'depth32float',
    // Occluders are told from the surface by their place, so the depth needs no bias
    bias: { constant: 0, slope: 0 },
    enabled,
    label: 'area shadow',
    resizable: false,
    name: 'areaShadowMap',
    place,
  });
  const comparing = root.createComparisonSampler({
    compare: 'greater',
    magFilter: 'linear',
    minFilter: 'linear',
  });

  /** Returns where a point stands from the middle of a part of the panel. */
  const fromPart = (part: number, turn: number, p: d.v3f, k: number) => {
    'use gpu';
    const shadow = uniform.$[k];
    const column = d.f32(part % d.u32(shadow.grid.x));
    const row = std.floor(d.f32(part) / shadow.grid.x);
    const middle = (d.vec2f(column, row) * 2 + 1 - shadow.grid) * shadow.half;
    return p - d.vec3f(middle.x * turn, middle.y, 0);
  };

  /**
   * Follows one ray from a point to a part of the panel, over the whole way, and returns 1 when it
   * gets through, or 0. `spot` is on the part, `turn` shifts the steps, and `toss` turns what
   * blocks part of a ray into a hit or a miss.
   */
  const walk = (
    p: d.v3f,
    n: d.v3f,
    spot: d.v2f,
    layer: number,
    turn: number,
    toss: number,
    k: number,
  ) => {
    'use gpu';
    const shadow = uniform.$[k];
    const eye = p.z + shadow.back;
    const toMap = size / (TANGENT * 2);
    const deep = 1 / shadow.back;
    const span = 1 / (deep - 1 / shadow.far);
    const start = size / 2 + (spot - p.xy) * (toMap / p.z);
    const drift = (p.xy * shadow.back - spot * eye) * (toMap / p.z);
    // The surface over the map, linear in a texel's place and the inverse of its distance from the eye
    const divisor = -(n.z * shadow.back + std.dot(p, n)) * toMap;
    const offset = (n.x + n.y) * (size / 2 - 0.5) + n.z * toMap - 1;
    const surface = (std.dot(n.xy, start - 0.5) - offset) / divisor;
    const climb = std.dot(n.xy, drift) / divisor;
    const slope = (std.abs(n.x) + std.abs(n.y)) / divisor;
    for (let share = SHORTEST * std.pow(PACE, turn); share < 1; share *= PACE) {
      const inverse = 1 / (eye - p.z * share);
      const at = start + drift * inverse;
      const uv = at / size;
      // A ray from far to the side enters the map on its way
      if (std.any(std.ne(uv, std.saturate(uv)))) continue;
      const above = surface + climb * inverse + slope;
      const next = std.min(share * (Math.sqrt(PACE) * (1 + THICK)), 1);
      let near = 1 / (eye - p.z * (share / Math.sqrt(PACE)));
      let nearer = 1 / (eye - p.z * next);
      if (divisor > 0) {
        near = std.max(near, above);
        nearer = std.max(nearer, above);
      } else {
        nearer = std.clamp(above, near, nearer);
      }
      const ends = (deep - d.vec2f(near, nearer)) * span;
      const hides =
        std.textureSampleCompareLevel(layered.depth, comparing.$, uv, layer, ends.x) -
        std.textureSampleCompareLevel(layered.depth, comparing.$, uv, layer, ends.y);
      if (hides > toss) return d.f32(0);
    }
    return d.f32(1);
  };

  /**
   * Sends one ray from a point to the panel of shadow `k` and returns 1 when it gets through, or 0.
   * `index` is its place in one endless sequence. It goes to one of four places, one on each part,
   * picked by the light they give the point, so many rays follow the light.
   */
  const probe = (at: d.v3f, normal: d.v3f, index: number, k: number) => {
    'use gpu';
    const shadow = uniform.$[k];
    if (shadow.slot === NO_SLOT) return d.f32(1);
    let p = (shadow.toPanel * d.vec4f(at, 1)).xyz;
    let n = (shadow.toPanel * d.vec4f(normal, 0)).xyz;
    // Past its range the panel gives no light to shadow
    const nearest = d.vec3f(std.max(std.abs(p.xy) - shadow.half * shadow.grid, d.vec2f()), p.z);
    if (std.dot(nearest, nearest) >= shadow.range * shadow.range) return d.f32(1);
    let layer = d.u32(k) * maps;
    let turned = d.f32(1);
    if (p.z < 0) {
      if (shadow.faces < 2) return d.f32(1);
      p = p * d.vec3f(-1, 1, -1);
      n = n * d.vec3f(-1, 1, -1);
      layer += PARTS;
      turned = -1;
    }
    if (std.dot(std.abs(n.xy), shadow.half * shadow.grid) <= std.dot(p, n)) return d.f32(0);

    let lights = d.vec4f();
    for (const i of tgpu.unroll([0, 1, 2, 3])) {
      const q = fromPart(d.u32(i), turned, p, k);
      // Averages the slant over the part, some of which may lie under the horizon
      const slant = -std.dot(q, n);
      const tilt = std.dot(std.abs(n.xy), shadow.half);
      const above = std.max(slant + tilt, 0);
      const squared = std.dot(q, q);
      lights[i] =
        std.select((above * above) / std.max(tilt * 4, 1e-6), slant, slant >= tilt) /
        (squared * squared);
    }
    // The two numbers that pick the part go on, stretched, as the place on it, so many rays cover
    // the whole panel as evenly as they would one part
    let places = d.vec2f(d.f32(index * d.u32(SPOT_X)), d.f32(index * d.u32(SPOT_Y))) / TURN;
    const square = shadow.grid.x === 2;
    const flat = shadow.grid.x > 2;
    const half = split(
      lights.x + lights.y,
      lights.z + lights.w,
      std.select(places.y, places.x, flat),
    );
    const pair = std.select(lights.xy, lights.zw, half.y > 0);
    const last = split(pair.x, pair.y, std.select(half.x, places.x, square));
    if (square) places = d.vec2f(last.x, half.x);
    else places = std.select(d.vec2f(places.x, last.x), d.vec2f(last.x, places.y), flat);
    const part = d.u32(half.y * 2 + last.y);
    const from = fromPart(part, turned, p, k);
    let spot = (places * 2 - 1) * shadow.half;
    // Turned round the middle, a place under the horizon mostly comes above it
    if (std.dot(d.vec3f(spot, 0) - from, n) <= 0) spot = spot * -1;
    // The corner that rises the most is above it if any place is
    if (std.dot(d.vec3f(spot, 0) - from, n) <= 0) spot = std.sign(n.xy) * shadow.half;
    const turn = d.f32(index * d.u32(PACED)) / TURN;
    const toss = d.f32(index * d.u32(TOSSED)) / TURN;
    return walk(from, n, spot, layer + part, turn, toss, k);
  };

  const smooth = createAreaSmooth(root, options, { count, probe });

  /** Returns the shares of every panel at a point, all of them where none casts a shadow. */
  const sharesAt = (at: d.v3f, facing: d.v3f) => {
    'use gpu';
    let casts = false;
    for (const k of tgpu.unroll(std.range(count))) casts = casts || uniform.$[k].slot !== NO_SLOT;
    if (!casts) return d.vec4f(1);
    return smooth.shares(at, facing);
  };

  /** Picks the share of the light in a slot, or all of a light without a shadow. */
  const shareOf = (shares: d.v4f, slot: number) => {
    'use gpu';
    for (const k of tgpu.unroll(std.range(count))) {
      if (uniform.$[k].slot === d.u32(slot)) return shares[k];
    }
    return d.f32(1);
  };

  const { record, initAsync } = handle;
  const destroy = () => {
    layered.destroy();
    smooth.destroy();
  };
  const shadow: AreaShadow = Object.assign(handle, {
    part: smooth.part,

    record(
      frame: Frame | TgpuCommandEncoder,
      casters: Drawn | readonly Drawn[],
      given?: AreaShadowRecordOptions,
    ) {
      const writes = given?.timestampWrites;
      const { opening, closing } = profiler.split(writes);
      const drew = record(frame, casters, {
        redraw: given?.redraw,
        timestampWrites: opening as profiler.TimestampWrites | undefined,
      });
      // Recording places the shadows, which finds the lights that are gone or light nothing
      if (used.every((layers) => layers === 0)) {
        if (writes) profiler.untimedFrame(frame, writes);
        smooth.rest();
        return;
      }
      smooth.record(frame, drew ? undefined : opening, closing);
    },

    async initAsync(compile: pipelines.Compile = pipelines.compile) {
      await Promise.all([initAsync(compile), smooth.initAsync(compile)]);
    },

    destroy,
    [Symbol.dispose]: destroy,
  });
  return { handle: shadow, shares: sharesAt, shareOf };
}
