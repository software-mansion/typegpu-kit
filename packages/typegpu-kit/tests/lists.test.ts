import { d, tgpu } from 'typegpu';
import { expect, expectTypeOf, it } from 'vitest';
import * as lists from '../src/lists.ts';
import * as rows from '../src/rows.ts';
import * as table from '../src/table.ts';
import { recordingRoot } from '../src/testing.ts';
import { recorded } from './recorded.ts';

const Block = table.define('Block', { host: { kind: d.u32 } });
const DRAWS = [{ vertexCount: 6 }, { indexCount: 36, firstIndex: 12, baseVertex: 4 }] as const;

function setup() {
  const recording = recordingRoot();
  const blocks = table.create(recording.root, Block, { capacity: 1000 });
  const live = lists.create(recording.root, blocks.live(), {
    group: blocks.gpu.kind,
    draws: DRAWS,
  });
  return { ...recording, blocks, live };
}

it('dispatches over the table span, uploading what changed, and compiles to one append a row', async () => {
  const { root, log, blocks, live } = setup();
  await live.initAsync();
  const kernel = log.shaders.find((wgsl) => wgsl.includes('Block_alive'))!;
  expect(kernel).toContain('atomicAdd');
  expect(kernel).not.toContain('workgroupBarrier');
  const compact = () =>
    recorded(log, () => {
      const pass = root.createCommandEncoder().beginComputePass();
      live.compact(pass);
      pass.end();
    }).filter((event) => event === 'dispatch').length;
  expect(compact()).toBe(1); // an empty table leaves only the records to write
  const writes = log.writes.length;
  for (let i = 0; i < 300; i++) blocks.add({ kind: i % 2 });
  expect(compact()).toBe(2);
  expect(log.writes.length).toBeGreaterThan(writes);
  const counts = log.counts();
  compact();
  expect(log.counts()).toEqual(counts);
});

it('draws and dispatches each group at its own record, once something listed it', () => {
  const { root, bytes, live } = setup();
  const args = new Uint32Array(bytes(root.unwrap(live.args)).buffer);
  expect([...args]).toEqual([6, 0, 0, 0, 0, 36, 0, 12, 4, 0, 1, 1, 1, 1, 1, 1]);

  const calls: string[] = [];
  const drawer = {
    drawIndirect: (_: unknown, offset: number) => calls.push(`draw ${offset}`),
    drawIndexedIndirect: (_: unknown, offset: number) => calls.push(`indexed ${offset}`),
  };
  expect(() => live.groups[0].draw(drawer)).toThrow('Record `compact(pass)`');
  const pass = root.createCommandEncoder().beginComputePass();
  live.compact(pass);
  pass.end();
  live.groups[0].draw(drawer);
  live.groups[1].draw(drawer);
  expect(calls).toEqual(['draw 0', 'indexed 20']);

  // Only lists given draws draw
  const plain = lists.create(root, { capacity: 4 }, { groups: 2 });
  expectTypeOf(plain).toEqualTypeOf<lists.Lists<lists.Group>>();
  // @ts-expect-error -- nothing to draw
  expect(() => plain.groups[0].draw(drawer)).toThrow();
});

it('lets one shader read two lists, each through its own slots', () => {
  const { root, blocks, live } = setup();
  const cubes = lists.create(root, blocks.live(), {});
  const out = root.createMutable(d.arrayOf(d.u32, 2));
  const kernel = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    out.$[0] = live.groups[1].slot(0);
    out.$[1] = cubes.groups[0].slot(0);
  });
  const wgsl = tgpu.resolve([root.createComputePipeline({ compute: kernel })]);
  expect(wgsl).toContain('var<storage, read> live_slots: array<u32, 2000>;');
  expect(wgsl).toContain('var<storage, read> live_slots_1: array<u32, 1000>;');
});

it('rejects what the device or the draws cannot take, at the literal that says it', () => {
  const { root } = recordingRoot({ limits: { maxComputeWorkgroupsPerDimension: 4 } });
  const small = recordingRoot({ limits: { maxStorageBufferBindingSize: 8 } }).root;
  expect(() => lists.create(small, { capacity: 4 }, {})).toThrow(/takes 16 bytes/);
  expect(() => lists.create(root, { capacity: 257 }, {})).toThrow(
    'The largest capacity it allows is 256.',
  );
  expect(() => lists.create(root, { capacity: 4 }, { groups: 3, draws: DRAWS })).toThrow(
    'got 3 groups but 2 draws',
  );
  // @ts-expect-error -- no such option
  lists.create(root, { capacity: 8 }, { typo: true }).destroy();
  // @ts-expect-error -- the rows come second, not among the options
  expect(() => lists.create(root, { capacity: 8 })).toThrow();
  const list: rows.List = lists.create(root, { capacity: 8 }, {}).groups[0];
  expect(list.capacity).toBe(8);
});
