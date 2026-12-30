// How the cloth is laid out in memory and on the phone, and what steers it from frame to frame

import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { CLOTH, CLOTH_SIZE, PARTICLES, PHONE, PHONE_HALF, roundRect } from './stage.ts';

export const { columns: COLUMNS, rows: ROWS, spacing: SPACING, thick: THICK } = CLOTH;
const GROUP = 8;

/** The row the handle is sewn to, a little up from the front hem. */
export const HANDLE_ROW = 8;
/** The particle at the middle of the front hem, which the handle is sewn to. */
export const HANDLE = Math.floor(COLUMNS / 2) + COLUMNS * HANDLE_ROW;

/** What changes from frame to frame. */
export const Moment = d.struct({
  /** Where the hand is as the frame starts. */
  hand: d.vec3f,
  /** Seconds one step moves the simulation. */
  dt: d.f32,
  pull: d.vec3f,
  /** 1 while the hand holds the cloth. */
  grip: d.f32,
  /** Friction between the cloth and what touches it. */
  slip: d.f32,
  /** How hard the air holds a sheet moving flat against it, per second. */
  air: d.f32,
  /** How easily it bends and shears, 0 for stiff. */
  drape: d.f32,
  /** How firmly its thickness smooths fine creases, from 0 to 1. */
  body: d.f32,
  /** Height the things hover at, below 0 while they stand. */
  hover: d.f32,
  time: d.f32,
  /** The gust under a sheet being laid. */
  gust: d.vec3f,
  /** How strongly the glass draws the cloth to where it belongs on it, per second. */
  cling: d.f32,
  /** Share of its speed the cloth loses, per second. */
  calm: d.f32,
  /** 1 while a yank may set the coin spinning, and -1 once the spin tires. */
  twist: d.f32,
  /** 1 if the frame starts on an odd step. */
  odd: d.u32,
});

export const Points = d.arrayOf(d.vec4f, PARTICLES);
export const at = (column: number, row: number) => {
  'use gpu';
  return row * COLUMNS + column;
};

/** Where a particle belongs on the glass, in metres right and towards the viewer. */
export const flatOf = (cell: d.v2u) => {
  'use gpu';
  const middle = d.vec2f(CLOTH_SIZE[0], CLOTH_SIZE[1]) * 0.5;
  return (d.vec2f(cell) * SPACING - middle) * d.vec2f(1, -1) + d.vec2f(0, CLOTH.ahead);
};

/** Where a particle that belongs at `flat` lies on the phone, its margins straight down. */
export const laidAt = (flat: d.v2f) => {
  'use gpu';
  const half = d.vec2f(PHONE_HALF);
  const over = std.max(roundRect(flat, half, PHONE.corner), 0);
  const outer = std.max(std.abs(flat) - half + PHONE.corner, d.vec2f());
  const side = std.select(d.vec2f(-1), d.vec2f(1), std.ge(flat, d.vec2f()));
  const out = (outer / std.max(std.length(outer), 1e-6)) * side;
  const place = flat - out * (over * 0.96 - 0.004);
  return d.vec3f(place.x, THICK * 0.5 - over, place.y);
};

/** A kernel that runs once for each particle, given its column and row. */
export const kernelOf = (root: TgpuRoot, run: (input: { gid: d.v3u }) => undefined) =>
  root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [GROUP, GROUP],
      in: { gid: d.builtin.globalInvocationId },
    })(run),
  });
export type Kernel = ReturnType<typeof kernelOf>;

/** Runs a kernel over the whole cloth. */
export const over = (pass: TgpuComputePass, kernel: Kernel) => {
  pass.setPipeline(kernel);
  pass.dispatchWorkgroups(Math.ceil(COLUMNS / GROUP), Math.ceil(ROWS / GROUP));
};
