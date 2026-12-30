import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { CELLS } from './week.ts';

/** What the waterfall remembers of the front edge: its columns, and how many ticks. */
export const EDGE = { columns: CELLS.x / 2, ages: 100 } as const;

/** Remembers what went over the front edge, so that the falling sheet is what once left it. */
export function createEdge(
  root: TgpuRoot,
  /** Height, depth and speed of the water in a cell. */
  waterIn: (cell: d.v2i) => d.v3f,
) {
  /** Height, depth and speed, a row for each of the last ticks. */
  const rows = root.createBuffer(d.arrayOf(d.vec4f, EDGE.columns * EDGE.ages)).$usage('storage');
  const row = rows.as('mutable');
  const seen = rows.as('readonly');
  /** The row of the last tick. */
  const turns = root.createBuffer(d.u32).$usage('storage');
  const turn = turns.as('mutable');
  const turnSeen = turns.as('readonly');

  const turnOver = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    turn.$ = (turn.$ + 1) % EDGE.ages;
  });
  const spill = tgpu.computeFn({
    workgroupSize: [16],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= EDGE.columns) {
      return;
    }
    let sum = d.vec3f();
    for (let k = -2; k <= 2; k++) {
      const x = std.clamp(d.i32(gid.x) * 2 + k, 0, CELLS.x - 1);
      sum += waterIn(d.vec2i(x, CELLS.z - 2));
    }
    row.$[turn.$ * EDGE.columns + gid.x] = d.vec4f(sum / 5, 0);
  });
  const turning = root.createComputePipeline({ compute: turnOver });
  const spilling = root.createComputePipeline({ compute: spill });

  return {
    /** Notes a tick, in a compute pass. */
    remember(pass: TgpuComputePass) {
      turning.with(pass).dispatchWorkgroups(1);
      spilling.with(pass).dispatchWorkgroups(Math.ceil(EDGE.columns / 16));
    },
    /** Height, depth and speed at a column some ticks ago, from a vertex stage. */
    at: (column: number, ago: number) => {
      'use gpu';
      const then = (turnSeen.$ + EDGE.ages - std.min(ago, EDGE.ages - 1)) % EDGE.ages;
      return seen.$[then * EDGE.columns + std.min(column, EDGE.columns - 1)].xyz;
    },
  };
}
