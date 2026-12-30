// The threads of the sheet: distance constraints coloured into batches whose pairs share no point

import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import type { Points } from './grid.ts';
import { SHEET } from './layout.ts';

const { columns: COLUMNS, rows: ROWS, gap: GAP } = SHEET;

const Batch = d.struct({
  /** Grid offsets of a pair's two points from its base. */
  first: d.vec2u,
  second: d.vec2u,
  /** 1 to alternate batches down the rows, 0 across the columns. */
  axis: d.u32,
  stride: d.u32,
  colour: d.u32,
  /** 1 to only pull a pair together, 0 to push it apart too. */
  slack: d.u32,
  rest: d.f32,
  /** Compliance over the substep squared. */
  softness: d.f32,
});
const Pairs = tgpu.bindGroupLayout({ batch: { uniform: Batch } }).$name('batch');

/** The batches of a substep, long reaches first and the threads themselves last. */
function batches(bend: number): d.InferInput<typeof Batch>[] {
  const list: d.InferInput<typeof Batch>[] = [];
  const along = (stride: number, slack: number, softness: number) => {
    for (const axis of [0, 1]) {
      for (const colour of [0, 1]) {
        list.push({
          first: [0, 0],
          second: axis === 0 ? [stride, 0] : [0, stride],
          axis,
          stride,
          colour,
          slack,
          rest: stride * GAP,
          softness,
        });
      }
    }
  };
  along(16, 1, 0);
  along(4, 1, 0);
  along(2, 0, bend);
  for (const flip of [0, 1]) {
    for (const colour of [0, 1]) {
      list.push({
        first: [flip, 0],
        second: [1 - flip, 1],
        axis: 0,
        stride: 1,
        colour,
        slack: 0,
        rest: Math.SQRT2 * GAP,
        softness: 6,
      });
    }
  }
  along(1, 0, 0);
  return list;
}

/** Compliance of the bend for a starch from 0 to 1. */
const softnessOf = (starch: number) => 60 * (1 - starch) ** 2 + 1.5;

/** Holds the points of `at` to the distances the cotton is woven at. */
export function createThreads(root: TgpuRoot, at: Points, starch: number) {
  /** Solves one batch of distance constraints. */
  const solve = tgpu.computeFn({
    workgroupSize: [8, 8],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const batch = Pairs.$.batch;
    const lane = std.select(gid.x, gid.y, batch.axis === 1);
    const other = std.select(gid.y, gid.x, batch.axis === 1);
    const along =
      (std.intdiv(lane, batch.stride) * 2 + batch.colour) * batch.stride + (lane % batch.stride);
    const base = std.select(d.vec2u(along, other), d.vec2u(other, along), batch.axis === 1);
    const corner = base + std.max(batch.first, batch.second);
    if (corner.x >= COLUMNS || corner.y >= ROWS) return;

    const a = (base.y + batch.first.y) * COLUMNS + base.x + batch.first.x;
    const b = (base.y + batch.second.y) * COLUMNS + base.x + batch.second.x;
    const pa = at.$[a].xyz;
    const pb = at.$[b].xyz;
    const apart = pb - pa;
    const length = std.length(apart);
    const stretch = length - batch.rest;
    if (length < 1e-6 || (batch.slack === 1 && stretch < 0)) return;

    const push = apart * (stretch / (length * (2 + batch.softness)));
    at.$[a] = d.vec4f(pa + push, 1);
    at.$[b] = d.vec4f(pb - push, 1);
  });

  const pipeline = root.createComputePipeline({ compute: solve });
  const solves = batches(softnessOf(starch)).map((batch) => {
    const uniform = root.createUniform(Batch, batch);
    const lanes = (count: number) => Math.ceil(count / (2 * batch.stride)) * batch.stride;
    const threads = batch.axis === 0 ? [lanes(COLUMNS), ROWS] : [COLUMNS, lanes(ROWS)];
    return {
      batch,
      uniform,
      group: root.createBindGroup(Pairs, { batch: uniform }),
      size: threads.map((count) => Math.ceil(count / 8)) as [number, number],
    };
  });

  return {
    /** Solves every batch once. */
    record(pass: TgpuComputePass) {
      pass.setPipeline(pipeline);
      for (const { group, size } of solves) {
        pass.setBindGroup(Pairs, group);
        pass.dispatchWorkgroups(...size);
      }
    },
    /** Sets how stiff the cotton is to bend, from 0 to 1. */
    setStarch(value: number) {
      for (const { batch, uniform } of solves) {
        if (batch.stride === 2) uniform.patch({ softness: softnessOf(value) });
      }
    },
  };
}
