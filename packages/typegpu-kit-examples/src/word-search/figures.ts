// The things the words turn into: each a distance field, cast into cells the size of a letter, with
// how much ink every part of every cell wants

import { frames, type Frame } from '@typegpu/kit';
import { d, std, tgpu, type TgpuCommandEncoder, type TgpuRoot } from 'typegpu';
import type { Sheet } from './sheet.ts';
import { TOWARD, UP } from './stage.ts';

/** Figures there can be at once, and the cells each has. */
export const SLOTS = 2;
export const COLUMNS = 92;
export const ROWS = 54;
export const CELLS = SLOTS * COLUMNS * ROWS;
/** A cell's size on the page, and the height of the capital in it. */
export const CELL = d.vec2f(0.145, 0.172);
export const CELL_EM = 0.142;
/** Rays through a cell, and the regions of a letter they are gathered in. */
const RAYS = d.vec2u(6, 8);
const REGIONS = d.vec2u(3, 4);
export const REGION_COUNT = REGIONS.x * REGIONS.y;
const RAY_COUNT = RAYS.x * RAYS.y;
/** Rays of a region, across and down. */
const SHARE = d.vec2u(RAYS.x / REGIONS.x, RAYS.y / REGIONS.y);
/** The sum of squares of how far a cell's rays are from its middle, in rays, for a slope by least squares. */
const squares = (n: number) => (n * (n * n - 1)) / 12;
const SPREAD = d.vec2f(squares(RAYS.x) * RAYS.y, squares(RAYS.y) * RAYS.x);
const WIDTH = COLUMNS * RAYS.x;
const HEIGHT = ROWS * RAYS.y;

const STEPS = 44;
const HIT = 0.0025;
/** Local units in front of and behind a figure's middle that rays cross. */
const DEEP = 1.15;

export const Figure = d.struct({
  /** Its middle in the world, how it is rolled in the view, and units to a unit of its field. */
  origin: d.vec3f,
  roll: d.f32,
  scale: d.f32,
  /** Seconds it has lived. */
  time: d.f32,
  /** How far from `heart` letters answer its call, and 0 when it has gone. */
  reach: d.f32,
  heart: d.vec2f,
  /** What moves in it, from the `Pose` of its creature. */
  a: d.vec4f,
  b: d.vec4f,
});
export const Figures = d.arrayOf(Figure, SLOTS);

/** The figure a ray is cast for. */
export const pose = tgpu.privateVar(Figure);

/** Numbers a creature's field reads as it likes: each creature makes its own from named ones. */
export interface Pose {
  a: [number, number, number, number];
  b: [number, number, number, number];
}

export interface Creature {
  /** The distance to it from a local point, and which part is nearest. */
  readonly field: (p: d.v3f) => d.v2f;
  /** How dark a point of it is, from 0 to 1, unlit. */
  readonly ink: (p: d.v3f, normal: d.v3f, part: number) => number;
}

/** What rays found in a cell: ink by region, the paper it hides and where it is. */
const Gathered = d.struct({
  a: d.vec4f,
  b: d.vec4f,
  c: d.vec4f,
  z: d.f32,
  cover: d.f32,
  slope: d.vec2f,
});
/** What a cell asks for: ink by region from the top left, and where its letter goes. */
export const Cell = d.struct({
  a: d.vec4f,
  b: d.vec4f,
  c: d.vec4f,
  at: d.vec3f,
  /** Mean ink, 0 where it wants no letter. */
  want: d.f32,
  slope: d.vec2f,
  /** How far the best letter of the alphabet is from what it asks for. */
  best: d.f32,
});

const Look = d.struct({ contrast: d.f32 });
const toward = d.vec3f(...TOWARD);
const upward = d.vec3f(...UP);

/** A figure's axes across, up and toward the eye. */
export const acrossOf = (roll: number) => {
  'use gpu';
  return d.vec3f(1, 0, 0) * std.cos(roll) + upward * std.sin(roll);
};
export const upOf = (roll: number) => {
  'use gpu';
  return upward * std.cos(roll) - d.vec3f(1, 0, 0) * std.sin(roll);
};

const Quad = {
  position: d.builtin.position,
  uv: d.vec2f,
  slot: d.interpolate('flat', d.u32),
};

export function createFigures(
  root: TgpuRoot,
  sheet: Sheet,
  creatures: Readonly<Record<string, Creature>>,
) {
  const poses = root.createUniform(Figures);
  const look = root.createUniform(Look, { contrast: 1 });
  const cast = root
    .createTexture({ size: [WIDTH, HEIGHT * SLOTS], format: 'rgba16float' })
    .$usage('render', 'sampled');
  const rays = cast.createView(d.texture2d(d.f32));
  const gathered = root.createMutable(d.arrayOf(Gathered, CELLS));
  const cells = root.createMutable(d.arrayOf(Cell, CELLS));

  const vertex = tgpu.vertexFn({
    in: { index: d.builtin.vertexIndex, instance: d.builtin.instanceIndex },
    out: Quad,
  })(({ index, instance }) => {
    'use gpu';
    const uv = d.vec2f(d.f32(index & 1), d.f32(index >>> 1));
    const y = (uv.y + d.f32(instance)) / SLOTS;
    return { position: d.vec4f(uv.x * 2 - 1, 1 - y * 2, 0, 1), uv, slot: instance };
  });

  const pipelineOf = ({ field, ink }: Creature, label: string) => {
    const normalAt = (p: d.v3f) => {
      'use gpu';
      const e = d.vec2f(1, -1) * 0.004;
      return std.normalize(
        e.xyy * field(p + e.xyy).x +
          e.yyx * field(p + e.yyx).x +
          e.yxy * field(p + e.yxy).x +
          e.xxx * field(p + e.xxx).x,
      );
    };
    const fragment = tgpu.fragmentFn({
      in: { uv: d.vec2f, slot: d.interpolate('flat', d.u32) },
      out: d.vec4f,
    })(({ uv, slot }) => {
      'use gpu';
      pose.$ = Figure(poses.$[slot]);
      const roll = pose.$.roll;
      const scale = pose.$.scale;
      const flat = (uv - 0.5) * d.vec2f(1, -1) * CELL * d.vec2f(COLUMNS, ROWS);
      let p = d.vec3f(flat / scale, DEEP);
      let part = d.f32(-1);
      for (let i = 0; i < STEPS; i++) {
        const near = field(p);
        if (near.x < HIT) {
          part = near.y;
          break;
        }
        p.z -= near.x * 0.92;
        if (p.z < -DEEP) break;
      }
      if (part < 0) return d.vec4f();
      const across = acrossOf(roll);
      const up = upOf(roll);
      const world = pose.$.origin + across * flat.x + up * flat.y + toward * p.z * scale;
      // Under the paper, or on the far side of it
      if (world.z < sheet.at(world.xy).x) return d.vec4f();

      const normal = normalAt(p);
      const turned = across * normal.x + up * normal.y + toward * normal.z;
      const sun = std.saturate(std.dot(turned, std.normalize(d.vec3f(-0.5, 0.45, 0.74))));
      const dark = ink(p, normal, part);
      // An engraver's light: lit planes stay paper, the rest closes up, and edges are drawn
      const lit = std.smoothstep(0.1, 0.95, sun);
      const shaded = dark * std.mix(1.25, 0.74, lit) + (1 - dark) * std.mix(0.24, 0, lit);
      const rim = std.smoothstep(0.42, 0.12, normal.z);
      const tone = std.saturate(std.max(shaded, rim * 0.8));
      return d.vec4f(tone, 1, p.z * scale, 0);
    });
    return root
      .createRenderPipeline({
        vertex,
        fragment,
        targets: { format: 'rgba16float' },
        primitive: { topology: 'triangle-strip' },
      })
      .$name(label);
  };
  const casting = Object.fromEntries(
    Object.entries(creatures).map(([key, creature]) => [key, pipelineOf(creature, `cast ${key}`)]),
  );

  const gather = tgpu.computeFn({
    workgroupSize: [8, 8],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= COLUMNS || gid.y >= ROWS * SLOTS) return;
    const ink = d.arrayOf(d.f32, REGION_COUNT)();
    let cover = d.f32(0);
    let z = d.f32(0);
    let slope = d.vec2f(0);
    for (let y = d.u32(0); y < RAYS.y; y++) {
      for (let x = d.u32(0); x < RAYS.x; x++) {
        const texel = std.textureLoad(rays.$, gid.xy * RAYS + d.vec2u(x, y), 0);
        const region = std.intdiv(y, SHARE.y) * REGIONS.x + std.intdiv(x, SHARE.x);
        ink[region] += (texel.x * texel.y) / (SHARE.x * SHARE.y);
        cover += texel.y;
        z += texel.z * texel.y;
        const from = d.vec2f(d.f32(x) - (RAYS.x - 1) / 2, (RAYS.y - 1) / 2 - d.f32(y));
        slope += from * texel.z * texel.y;
      }
    }
    const spread = SPREAD * (CELL / d.vec2f(RAYS));
    const whole = cover > RAY_COUNT - 1;
    gathered.$[gid.y * COLUMNS + gid.x] = Gathered({
      a: d.vec4f(ink[0], ink[1], ink[2], ink[3]),
      b: d.vec4f(ink[4], ink[5], ink[6], ink[7]),
      c: d.vec4f(ink[8], ink[9], ink[10], ink[11]),
      z: z / std.max(cover, 1),
      cover: cover / RAY_COUNT,
      slope: std.select(d.vec2f(), slope / spread, whole),
    });
  });

  /** The ink of a region counted across a figure's whole grid. */
  const regionAt = (slot: number, at: d.v2i) => {
    'use gpu';
    const inside = std.clamp(at, d.vec2i(0), d.vec2i(COLUMNS * 3 - 1, ROWS * 4 - 1));
    const cell = d.vec2u(inside) / REGIONS;
    const region = d.vec2u(inside) % REGIONS;
    const found = gathered.$[(slot * ROWS + cell.y) * COLUMNS + cell.x];
    const k = region.y * REGIONS.x + region.x;
    if (k < 4) return found.a[k];
    if (k < 8) return found.b[k - 4];
    return found.c[k - 8];
  };

  /**
   * Sharpens each cell before letters are compared with it: a region beside a darker one, in this
   * cell or the next, gives its ink up, so edges ask for letters with an edge there.
   */
  const ask = tgpu.computeFn({
    workgroupSize: [8, 8],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= COLUMNS || gid.y >= ROWS * SLOTS) return;
    const slot = std.intdiv(gid.y, ROWS);
    const cell = d.vec2i(d.i32(gid.x), d.i32(gid.y - slot * ROWS));
    const index = gid.y * COLUMNS + gid.x;
    const figure = poses.$[slot];
    const found = gathered.$[index];
    const ink = d.arrayOf(d.f32, REGION_COUNT)();
    let sum = d.f32(0);
    let lean = d.vec2f(0);
    for (let y = 0; y < 4; y++) {
      for (let x = 0; x < 3; x++) {
        const at = cell * d.vec2i(3, 4) + d.vec2i(x, y);
        const out = d.vec2i(x - 1, std.select(1, -1, y < 2));
        const own = regionAt(slot, at);
        const next = std.max(
          regionAt(slot, at + d.vec2i(out.x, 0)),
          regionAt(slot, at + d.vec2i(0, out.y)),
          regionAt(slot, at + out),
        );
        const most = std.max(own, next, 0.001);
        const sharp = std.pow(own / most, 1 + look.$.contrast) * most;
        ink[y * 3 + x] = sharp;
        sum += sharp;
        lean += d.vec2f(d.f32(x) - 1, 1.5 - d.f32(y)) * sharp;
      }
    }
    const want = sum / 12;
    const shift = (lean / std.max(sum, 0.2)) * (CELL / d.vec2f(3, 4)) * 0.45 * (1 - found.cover);
    const middle = d.vec2f(d.f32(cell.x) + 0.5 - COLUMNS / 2, ROWS / 2 - d.f32(cell.y) - 0.5);
    const flat = middle * CELL + shift;
    const asks = figure.reach > 0 && want > 0.045;
    cells.$[index] = Cell({
      a: d.vec4f(ink[0], ink[1], ink[2], ink[3]),
      b: d.vec4f(ink[4], ink[5], ink[6], ink[7]),
      c: d.vec4f(ink[8], ink[9], ink[10], ink[11]),
      at:
        figure.origin +
        acrossOf(figure.roll) * flat.x +
        upOf(figure.roll) * flat.y +
        toward * found.z,
      want: std.select(0, want, asks),
      slope: found.slope,
      best: 0,
    });
  });

  const gathering = root.createComputePipeline({ compute: gather });
  const asking = root.createComputePipeline({ compute: ask });
  let cold = true;

  return {
    poses,
    cells,
    cast,
    look,

    /** Casts the figures named, by slot, and works out what their cells ask for. */
    record(frame: Frame | TgpuCommandEncoder, shown: readonly (string | undefined)[]) {
      const encoder = frames.encoderOf(frame);
      if (cold) {
        // Every creature once, for the next word found to make nothing new
        cold = false;
        const warming = encoder.beginRenderPass({ colorAttachments: { view: cast } });
        for (const pipeline of Object.values(casting)) pipeline.with(warming).draw(4, 1);
        warming.end();
      }
      const pass = encoder.beginRenderPass({ colorAttachments: { view: cast } });
      shown.forEach((key, slot) => {
        const pipeline = key && casting[key];
        if (pipeline) pipeline.with(pass).draw(4, 1, 0, slot);
      });
      pass.end();
      const compute = encoder.beginComputePass();
      gathering
        .with(compute)
        .dispatchWorkgroups(Math.ceil(COLUMNS / 8), Math.ceil((ROWS * SLOTS) / 8));
      asking
        .with(compute)
        .dispatchWorkgroups(Math.ceil(COLUMNS / 8), Math.ceil((ROWS * SLOTS) / 8));
      compute.end();
    },
  };
}

export type FiguresOf = ReturnType<typeof createFigures>;
