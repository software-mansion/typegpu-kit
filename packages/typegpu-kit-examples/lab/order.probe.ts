// KT1b: is the list's order as stable from frame to frame with one atomic per row? An `over`
// blended drawing flickers where two overlapping rows swap. Share of listed neighbours (slots
// within 256 of each other) that swap between two runs over the same rows.
import { d, std, tgpu } from 'typegpu';
import { it } from 'vitest';
import { lists } from '@typegpu/kit';
import { dawn } from './timing.ts';

it('order', async () => {
  const { root, destroy } = await dawn();
  const capacity = 65536;
  const flags = Array.from({ length: capacity }, () => (Math.random() < 0.3 ? 1 : 0));
  const rows = root.createReadonly(d.arrayOf(d.u32, capacity), flags);
  const alive = (i: number) => {
    'use gpu';
    return rows.$[i] === 1;
  };
  const old = lists.create(root, { capacity, alive });
  const slots = root.createBuffer(d.arrayOf(d.u32, capacity)).$usage('storage');
  const written = slots.as('mutable');
  const count = root.createMutable(d.atomic(d.u32));
  const pipeline = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [64], in: { gid: d.builtin.globalInvocationId } })(
      ({ gid }) => {
        'use gpu';
        if (alive(gid.x)) written.$[std.atomicAdd(count.$, 1)] = gid.x;
      },
    ),
  });
  const live = flags.reduce((a, b) => a + b, 0);
  const runs: Record<string, (() => Promise<number[]>)> = {
    'reserved per workgroup (now)': async () => {
      const encoder = root.createCommandEncoder();
      const pass = encoder.beginComputePass();
      old.compact(pass);
      pass.end();
      root.device.queue.submit([root.unwrap(encoder).finish()]);
      return (await old.slots.read()).slice(0, live);
    },
    'one atomic per row': async () => {
      count.write(0);
      pipeline.dispatchWorkgroups(capacity / 64);
      return (await slots.read()).slice(0, live);
    },
  };
  for (const [name, run] of Object.entries(runs)) {
    let swaps = 0;
    let pairs = 0;
    let moved = 0;
    let before = await run();
    for (let k = 0; k < 6; k++) {
      const after = await run();
      const at = new Int32Array(capacity).fill(-1);
      after.forEach((slot, i) => (at[slot] = i));
      const was = new Int32Array(capacity).fill(-1);
      before.forEach((slot, i) => (was[slot] = i));
      for (let i = 0; i < capacity; i++) {
        if (was[i] < 0) continue;
        if (was[i] !== at[i]) moved++;
        for (let j = i + 1; j < Math.min(i + 256, capacity); j++) {
          if (was[j] < 0) continue;
          pairs++;
          if (was[i] < was[j] !== at[i] < at[j]) swaps++;
        }
      }
      before = after;
    }
    console.log(
      `${name}: ${((swaps / pairs) * 100).toFixed(1)}% of near pairs swap, ${((moved / live / 6) * 100).toFixed(0)}% of rows move`,
    );
  }
  destroy();
});
