// The country's grid and the units everything on it shares

import { d, std, tgpu, type TgpuComputePass, type TgpuComputePipeline } from 'typegpu';

/** Cells across and down the print, multiples of 8. */
export const GRID = { x: 512, z: 640 };
/** Cells in a world unit. */
export const CELLS = 64;
/** The grid's sides in world units, centred on the origin, with +z towards the wrist. */
export const SIZE = d.vec2f(GRID.x / CELLS, GRID.z / CELLS);
/** World units from one ridge to the next. */
export const PERIOD = 0.7;
/** The print's half width and half height, and the power that squares its oval. */
const OVAL = d.vec3f(3.35, 4.4, 2.3);
/** Where the last ring lies. */
export const CORE = d.vec2f(0, -0.35);
/** The depth of the valley floors under the glass, at the rim and at the core. */
const FLOOR = d.vec2f(-0.3, -0.5);

/** The world point of a cell's centre. */
export const pointOf = (cell: d.v2u) => {
  'use gpu';
  return (d.vec2f(cell) + 0.5) / CELLS - SIZE * 0.5;
};

/** The texture coordinates of a world point. */
export const uvOf = (point: d.v2f) => {
  'use gpu';
  return point / SIZE + 0.5;
};

export const indexOf = (x: number, z: number) => {
  'use gpu';
  return z * GRID.x + x;
};

/** About how far inside the print a point lies, in world units, below 0 outside. */
export const insideOval = (point: d.v2f) => {
  'use gpu';
  const q = std.abs(point) / OVAL.xy;
  const reach = std.pow(std.pow(q.x, OVAL.z) + std.pow(q.y, OVAL.z), 1 / OVAL.z);
  return (1 - reach) * std.mix(OVAL.x, OVAL.y, std.saturate(q.y * q.y));
};

/** The height of the valley floor under a point. */
export const floorAt = (point: d.v2f) => {
  'use gpu';
  const near = std.smoothstep(1.3, 0.55, std.distance(point, CORE));
  return std.mix(FLOOR.x, FLOOR.y, near);
};

/** The corner of a card a vertex draws, from -1 to 1, for two triangles. */
export const cornerOf = (vertex: number) => {
  'use gpu';
  return d.vec2f(d.f32((d.u32(0x32) >>> vertex) & 1), d.f32((d.u32(0x2c) >>> vertex) & 1)) * 2 - 1;
};

/** A kernel that runs once for every cell. */
export const perCell = tgpu.computeFn({
  workgroupSize: [8, 8],
  in: { gid: d.builtin.globalInvocationId },
});

/** Runs a kernel of `perCell` over the grid. */
export function sweep(pass: TgpuComputePass, pipeline: TgpuComputePipeline) {
  pipeline.with(pass).dispatchWorkgroups(GRID.x / 8, GRID.z / 8);
}
