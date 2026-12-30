// How deep the stream runs over each row's lip, read back for what waits for it: the plane, the
// frog and the sound

import { readback, type Frame } from '@typegpu/kit';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { ROWS } from './layout.ts';
import type { Stone } from './stone.ts';
import type { Water } from './water.ts';

/** The gauge in the last pond, after the rows'. */
export const POND = ROWS;
const GAUGES = ROWS + 1;
/** Cells across the lip that a gauge averages. */
const SPAN = 9;

export function createGauges(root: TgpuRoot, stone: Stone, water: Water) {
  const { page } = stone;
  const buffer = root.createBuffer(d.arrayOf(d.f32, GAUGES)).$usage('storage');
  const gauge = buffer.as('mutable');
  const measure = tgpu.computeFn({
    workgroupSize: [GAUGES],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const lip = page.$.lips[gid.x]!;
    let deepest = d.f32();
    for (let k = 0; k < SPAN; k++) {
      const at = d.vec2i(lip.xy * page.$.cells) + d.vec2i(k - 4, 0);
      deepest = std.max(deepest, water.depth.$[water.indexOf(at)]);
    }
    gauge.$[gid.x] = deepest;
  });
  const measuring = root.createComputePipeline({ compute: measure });
  const reading = readback.create(root, buffer, { hz: 20 });

  return {
    /** Depth over the lip of row `k`, or in the `POND`, a few frames late. */
    at: (k: number) => reading.latest?.[k] ?? 0,
    record(pass: TgpuComputePass) {
      measuring.with(pass).dispatchWorkgroups(1);
    },
    /** Copies the gauges, after the pass that recorded them. */
    capture(frame: Frame) {
      reading.capture(frame);
    },
  };
}

export type Gauges = ReturnType<typeof createGauges>;
