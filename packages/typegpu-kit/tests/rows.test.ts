import { d, tgpu, type TgpuComputePass } from 'typegpu';
import { expect, it } from 'vitest';
import * as rows from '../src/rows.ts';
import * as table from '../src/table.ts';
import { recordingRoot } from '../src/testing.ts';

/** A pass that notes its dispatches. */
function noted() {
  const sizes: number[] = [];
  const pass = {
    setPipeline: () => {},
    dispatchWorkgroups: (x: number) => sizes.push(x),
  } as unknown as TgpuComputePass;
  return { pass, sizes };
}

it('visits the span of a table, uploading its changes first, and nothing while it is empty', () => {
  const { root, log } = recordingRoot();
  const Crab = table.define('Crab', { host: { size: d.f32 }, device: { age: d.f32 } });
  const crabs = table.create(root, Crab, { capacity: 256 });
  const { device } = crabs.gpu;
  const ageing = rows.each(root, crabs.live(), (i) => {
    'use gpu';
    device.$[i].age += 1;
  });
  const { pass, sizes } = noted();
  ageing.dispatch(pass);
  expect(sizes).toEqual([]);

  const ids = Array.from({ length: 65 }, () => crabs.add({ size: 1 }));
  const before = log.writes.length;
  ageing.dispatch(pass);
  expect(log.writes.length).toBeGreaterThan(before);
  crabs.remove(ids[64]);
  ageing.dispatch(pass);
  expect(sizes).toEqual([2, 1]);
  const settled = log.writes.length;
  ageing.dispatch(pass);
  expect(log.writes).toHaveLength(settled);
});

it('compiles away what a source leaves out, and fills what the body reads', async () => {
  const { root, log } = recordingRoot();
  const seen = root.createMutable(d.arrayOf(d.u32, 100));
  const step = tgpu.accessor(d.u32);
  const every = rows.each(
    root.pipe((cfg) => cfg.with(step, d.u32(3))),
    { capacity: 100 },
    function mark(i) {
      'use gpu';
      seen.$[i] = step.$;
    },
  );
  await every.initAsync();
  const wgsl = log.shaders.at(-1)!;
  expect(wgsl).toContain('>= 100u');
  expect(wgsl).toContain('= 3u');
  expect(wgsl.match(/var<(storage|uniform)/g)).toHaveLength(1);
  const { pass, sizes } = noted();
  every.dispatch(pass);
  expect(sizes).toEqual([2]);
});
