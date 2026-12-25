import type { Frame } from '../frames.ts';
import type { Checked, Inject } from '../inject.ts';
import type { Drawn } from '../passes.ts';
import type { RowId, Table } from '../table.ts';
import type { PointLight, SpotLight } from './lighting.ts';
import type { Point } from './shading.ts';
import {
  checkFilter,
  createLightShadows,
  comparison,
  type MapOptions,
  type Placing,
  type RecordOptions,
  type Redraw,
  type ShadowPasses,
  type Sized,
} from './shadowMap.ts';
import { pcf, pointShadowing, shadowSampler } from './shared.ts';
import { d, std, tgpu, type TgpuCommandEncoder, type TgpuRoot } from 'typegpu';
import { mat4, vec3 } from 'wgpu-matrix';

export interface PointShadowOptions extends MapOptions {
  /**
   * Sets how many lights can cast a shadow at once, each with six layers of the map. Shading
   * compares each in-range light with every shadow. Default 1.
   */
  readonly count?: number;
  /**
   * Sets the width and height of each layer in texels, above twice the filter's reach: 2 for
   * filter 1, 3 for 4 and 4 for 9. Default 512.
   */
  readonly size?: number;
}

/** Chooses the lights that draw this frame, for `prepare` or `record`. */
export type PointShadowPrepareOptions = Redraw<RowId>;

/** Configures one frame's `record`. */
export type PointShadowRecordOptions = RecordOptions<RowId>;

/**
 * The shadows of the point and spot lights that `cast` picks: depth from each light, six layers
 * per shadow. Use `add(renderer)` to build caster pipelines with depth bias, and
 * `record` to draw them each frame.
 */
export interface PointShadow extends ShadowPasses {
  /** Gives the number of shadows, each six layers of the map. */
  readonly count: number;
  /**
   * Gives a shadow to each light in `lights`, ids in the shadows' table, at most `count`. A light
   * that already casts keeps its shadow, a light left out frees its own, and a new one takes a free
   * shadow, so casting the same lights again writes nothing. A spot whose outer half-angle is at
   * most 60° draws one layer along its aim, and a wider spot or a point light draws six faces. A
   * light of no range or with a cone of no width draws nothing and shadows nothing. Throws for
   * more lights than `count`.
   */
  cast(lights: readonly RowId[]): void;
  /**
   * Chooses the layers that draw this frame before `renderer.cull`, which then culls only those:
   * the layers of each light `redraw` picks, and of a narrow spot only its one. The next `record`
   * draws exactly these and ignores its own `redraw`. Call it after `cast`, in the frame that
   * records: a change before that `record`, such as `cast` or `setSize`, drops the choice. Without
   * it, culling covers every layer.
   */
  prepare(options?: PointShadowPrepareOptions): void;
  /**
   * Places each shadow at its light from the table's CPU rows, then clears and draws the layers of
   * each shadowed light that `redraw` picks with the casters built by `add`, a depth pass per
   * layer. Call this while recording each frame, before drawing shaded surfaces. A removed light
   * frees its shadow. A frame that draws no layer writes a timer's timestamps from an empty
   * compute pass.
   */
  record(
    frame: Frame | TgpuCommandEncoder,
    casters: Drawn | readonly Drawn[],
    options?: PointShadowRecordOptions,
  ): void;
}

/** A table of lights the CPU places, with or without cones. */
export type LampTable = Table<typeof PointLight> | Table<typeof SpotLight>;

const FACES = 6;
/** Places one light's shadow. */
const LightShadow = /* @__PURE__ */ d.struct({
  views: /* @__PURE__ */ d.arrayOf(d.mat4x4f, FACES),
  /** Holds the slot of the light casting this shadow, or `NO_SLOT`. */
  slot: d.u32,
  /** Holds 6 for a cube of faces and 1 for a narrow spot. */
  faces: d.u32,
  /** Holds one texel's width in texture coordinates. */
  texel: d.f32,
  /** Holds one texel's width in world units per unit of distance from the light. */
  spread: d.f32,
});
const MATRIX = 16;
/** Where the face count and the two floats after it sit, in words. */
const COUNT = FACES * MATRIX + 1;

type Vec3 = readonly [number, number, number];
const X: Vec3 = [1, 0, 0];
const Y: Vec3 = [0, 1, 0];
const Z: Vec3 = [0, 0, 1];
const back = ([x, y, z]: Vec3): Vec3 => [-x, -y, -z];
/** The cube faces, `+x, -x, +y, -y, +z, -z`, each with an up direction off its axis. */
const AXES = [
  [X, Y],
  [back(X), Y],
  [Y, back(Z)],
  [back(Y), Z],
  [Z, Y],
  [back(Z), Y],
] as const;
/** Spots at most this wide, as the cosine of their outer half-angle, draw one layer. */
const NARROW = 0.5;
/** Near is this share of a light's range. */
const NEAR = 0.02;

const faceOf = (away: d.v3f, faces: number) => {
  'use gpu';
  if (faces < 2) return d.u32(0);
  const a = std.abs(away);
  if (a.x >= a.y && a.x >= a.z) return std.select(d.u32(1), d.u32(0), away.x > 0);
  if (a.y >= a.z) return std.select(d.u32(3), d.u32(2), away.y > 0);
  return std.select(d.u32(5), d.u32(4), away.z > 0);
};

/**
 * Creates shadows for up to `count` lights of a table, which its `cast` picks. Give them to the
 * lights with `lighting.points(lamps, { shadow })`. For a light loop of your own, fill the pipeline
 * with their `inject()` and read them with `shading.lampShadowed`.
 *
 * @param lights a table of `PointLight` or `SpotLight`, placed from the CPU
 * @returns shadows you record each frame and destroy
 */
export function pointShadow<const O = {}>(
  root: TgpuRoot,
  lights: LampTable,
  options?: Checked<O, PointShadowOptions> & PointShadowOptions,
): PointShadow & Sized<O>;
export function pointShadow(
  root: TgpuRoot,
  lights: LampTable,
  options: PointShadowOptions = {},
): PointShadow {
  const { count = 1, size = 512, filter = 4, lift = 1 } = options;
  checkFilter(filter, lift);
  // Six layers a shadow in one map, and its placement in one uniform array
  const { maxTextureArrayLayers, maxUniformBufferBindingSize } = root.device.limits;
  const most = Math.min(
    Math.floor(maxTextureArrayLayers / FACES),
    Math.floor(maxUniformBufferBindingSize / d.sizeOf(LightShadow)),
  );
  if (!(Number.isInteger(count) && count >= 1 && count <= most)) {
    throw new RangeError(
      `A point shadow's count is a whole number from 1 to ${most}, got ${count}.`,
    );
  }
  const side = Math.sqrt(filter);
  // A face covers 90° plus the filter's reach, so a filter at its edge stays inside it
  const margin = (side + 1) / 2;

  // A spot row holds every field of a point row, so both read positions and ranges alike
  type Id = RowId<typeof PointLight>;
  const points = lights as Table<typeof PointLight>;
  const spots = 'aim' in lights.fields ? (lights as Table<typeof SpotLight>).fields : undefined;
  const position = d.vec3f();
  const aim = d.vec3f();
  const cone = d.vec2f();
  const forward = new Float32Array(3);
  const up = new Float32Array(3);
  const target = new Float32Array(3);
  const view = new Float32Array(16);
  const projection = new Float32Array(16);
  const viewProjection = new Float32Array(16);

  const place = (id: RowId, at: number, first: number, into: Placing) => {
    points.fields.position.get(id as Id, position);
    const range = points.fields.range.get(id as Id);
    spots?.aim.get(id as never, aim);
    spots?.cone.get(id as never, cone);
    // glTF's offset is `-cos(outer) * scale`, and a scale of 0 lights every direction
    const edge = cone.x > 0 ? -cone.y / cone.x : -1;
    if (!(range > 0 && range < Infinity && edge < 1)) return 0;
    const narrow = edge >= NARROW && vec3.length(aim) > 0;
    const used = narrow ? 1 : FACES;
    const tangent = narrow ? Math.sqrt(1 - edge * edge) / edge : 1;
    const half = tangent * (into.size / (into.size - 2 * margin));
    mat4.perspective(2 * Math.atan(half), 1, range * NEAR, range, projection);

    for (let f = 0; f < used; f++) {
      vec3.copy(narrow ? vec3.normalize(aim, forward) : AXES[f][0], forward);
      vec3.copy(narrow ? (Math.abs(forward[1]) > 0.99 ? AXES[2][1] : Y) : AXES[f][1], up);
      mat4.lookAt(position, vec3.add(position, forward, target), up, view);
      into.views.write(first + f, view, projection);
      into.floats.set(mat4.multiply(projection, view, viewProjection), at + f * MATRIX);
    }
    into.words[at + COUNT] = used;
    into.floats[at + COUNT + 1] = 1 / into.size;
    into.floats[at + COUNT + 2] = (2 * half) / into.size;
    return used;
  };

  const { uniform, depth, handle } = createLightShadows(root, {
    ...options,
    count,
    size,
    fits(texels) {
      if (texels > 2 * margin) return;
      throw new RangeError(
        `A point shadow's size is above ${2 * margin} texels with filter ${filter}, got ${texels}.`,
      );
    },
    each: FACES,
    label: 'point shadow',
    Shadow: LightShadow,
    lights: {
      has: (id) => points.has(id as Id),
      slotOf: (id) => points.slotOf(id as Id),
    },
    place,
  });

  const shadowedAt = (point: Point, toLight: d.v3f, distance: number, k: number) => {
    'use gpu';
    const shadow = uniform.$[k];
    const lifted = point.position + point.normal * (distance * shadow.spread * lift);
    const face = faceOf(lifted - (point.position + toLight * distance), shadow.faces);
    const clip = uniform.$[k].views[face] * d.vec4f(lifted, 1);
    const at = clip.xyz / clip.w;
    if (clip.w <= 0 || at.z > 1) return d.f32(1);
    const uv = at.xy * d.vec2f(0.5, -0.5) + 0.5;
    return pcf(side)(depth.$, uv, d.u32(k) * FACES + face, at.z, shadow.texel);
  };

  const pointShadowed = (point: Point, toLight: d.v3f, distance: number, slot: number) => {
    'use gpu';
    for (const k of tgpu.unroll(std.range(count))) {
      if (uniform.$[k].slot === d.u32(slot)) return shadowedAt(point, toLight, distance, k);
    }
    return d.f32(1);
  };

  const sampler = comparison(root);
  const inject: Inject = (cfg) =>
    cfg.with(pointShadowing, pointShadowed).with(shadowSampler, () => sampler.$);
  return Object.assign(handle, { inject: () => inject }) as PointShadow;
}
