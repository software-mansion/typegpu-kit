// KT1: does the list need its workgroup barriers? One atomic per listed row (callable from any
// branch) against one per workgroup and group (every thread must call it, at the top level).
import { d, std, tgpu } from 'typegpu';
import { it } from 'vitest';
import { lists } from '@typegpu/kit';
import { ab, dawn, show } from './timing.ts';

it('append', async () => {
  const { root, takeErrors, destroy } = await dawn();
  for (const capacity of [4096, 65536, 1048576]) {
    for (const [share, groups] of [
      [1, 1],
      [0.1, 1],
      [1, 8],
    ] as const) {
      const rows = root.createReadonly(
        d.arrayOf(d.vec4u, capacity),
        Array.from({ length: capacity }, (_, i) =>
          d.vec4u(Math.random() < share ? 1 : 0, (i * 7919) % groups, 0, 0),
        ),
      );
      const alive = (i: number) => {
        'use gpu';
        return rows.$[i].x === 1;
      };
      const group = (i: number) => {
        'use gpu';
        return rows.$[i].y;
      };
      const old = lists.create(root, { capacity, alive, group, groups });

      const slots = root.createMutable(d.arrayOf(d.u32, capacity * groups));
      const counts = root.createMutable(d.arrayOf(d.atomic(d.u32), groups));
      const simple = (size: 64 | 256) =>
        root.createComputePipeline({
          compute: tgpu.computeFn({
            workgroupSize: [size],
            in: { gid: d.builtin.globalInvocationId },
          })(({ gid }) => {
            'use gpu';
            const i = gid.x;
            if (i >= capacity || !alive(i)) return;
            const g = group(i);
            const at = std.atomicAdd(counts.$[g], 1);
            slots.$[g * capacity + at] = i;
          }),
        });
      const reset = root.createComputePipeline({
        compute: tgpu.computeFn({
          workgroupSize: [64],
          in: { gid: d.builtin.globalInvocationId },
        })(({ gid }) => {
          'use gpu';
          if (gid.x < groups) std.atomicStore(counts.$[gid.x], 0);
        }),
      });
      const [a, b] = [simple(64), simple(256)];
      const run =
        (pipeline: typeof a, size: number) => (pass: Parameters<typeof old.compact>[0]) => {
          pass.setPipeline(pipeline);
          pass.dispatchWorkgroups(capacity / size);
          pass.setPipeline(reset);
          pass.dispatchWorkgroups(1);
        };
      const result = await ab(
        root,
        [
          { name: 'reserved per workgroup (now)', record: (pass) => old.compact(pass) },
          { name: 'one atomic per row, 64', record: run(a, 64) },
          { name: 'one atomic per row, 256', record: run(b, 256) },
        ],
        { repeats: capacity > 1e5 ? 10 : 40, rounds: 12 },
      );
      show(`${capacity} rows, ${share * 100}% live, ${groups} groups`, result);
      old.destroy();
    }
  }
  console.log(await takeErrors());
  destroy();
});
