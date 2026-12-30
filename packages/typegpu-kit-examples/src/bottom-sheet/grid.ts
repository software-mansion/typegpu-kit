// The sheet's grid of points, and what the kernels that run over it share

import { d, std, tgpu, type TgpuComputeFn, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { DRAWN, POINTS, SHEET, SIDE } from './layout.ts';

const { columns: COLUMNS, gap: GAP } = SHEET;

/** Material coordinates of a point: across from the middle, and up from the fold. */
export const materialOf = (index: number) => {
  'use gpu';
  return d.vec2f(
    d.f32(index % COLUMNS) * GAP - SIDE,
    d.f32(std.intdiv(index, COLUMNS)) * GAP + SHEET.low,
  );
};

/** The point of the drawn grid that lies on a point of the solver's. */
export const drawnAt = (index: number) => {
  'use gpu';
  return std.intdiv(index, COLUMNS) * 2 * DRAWN.columns + (index % COLUMNS) * 2;
};

/** No index: what an atomic cell holds when no point is in it. */
export const EMPTY = 0xffffffff;

/** Room for a value at every point the solver moves. */
export const createPoints = (root: TgpuRoot, label: string) =>
  root.createMutable(d.arrayOf(d.vec4f, POINTS)).$name(label);
export type Points = ReturnType<typeof createPoints>;

/** Makes a kernel that runs once for each index. */
export const eachPoint = tgpu.computeFn({
  workgroupSize: [64],
  in: { gid: d.builtin.globalInvocationId },
});

/** Compiles a kernel of `eachPoint`, and returns what records it over `count` indices. */
export const kernel = (root: TgpuRoot, compute: TgpuComputeFn, count = POINTS) => {
  const pipeline = root.createComputePipeline({ compute });
  return (pass: TgpuComputePass) => {
    pass.setPipeline(pipeline);
    pass.dispatchWorkgroups(Math.ceil(count / 64));
  };
};
