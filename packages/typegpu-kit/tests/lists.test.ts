import { d, tgpu } from 'typegpu';
import { expect, it } from 'vitest';
import * as lists from '../src/lists.ts';
import * as table from '../src/table.ts';
import { recordingRoot } from '../src/testing.ts';
import { recorded } from './recorded.ts';

const Block = table.define('Block', { host: { kind: d.u32, pos: d.vec3f } });
const CUBE = 1;
const DRAWS = [{ vertexCount: 6 }, { indexCount: 36, firstIndex: 12, baseVertex: 4 }];

const draws = (length: number) => Array.from({ length }, () => ({ vertexCount: 3 }));
const vars = (wgsl: string) =>
  (wgsl.match(/var<[^>]+> \w+: [^;]+/g) ?? []).map((v) => v.replace(/> \w+:/, '>:')).toSorted();

function setup(firstInstance = false) {
  const recording = recordingRoot(firstInstance ? { features: ['indirect-first-instance'] } : {});
  const blocks = table.create(recording.root, Block, { capacity: 1000 });
  const live = lists.create(recording.root, {
    ...blocks.live(),
    group: Block.kind.pipe(blocks.inject()),
    draws: DRAWS,
    firstInstance,
  });
  const args = new Uint32Array(recording.bytes(recording.root.unwrap(live.args)).buffer);
  return { ...recording, blocks, live, args };
}

function drawing({ root, blocks, live }: ReturnType<typeof setup>, read: (iid: number) => number) {
  const vertex = tgpu.vertexFn({
    in: { iid: d.builtin.instanceIndex },
    out: { position: d.builtin.position },
  })(({ iid }) => {
    'use gpu';
    return { position: d.vec4f(Block.pos(read(iid)), 1) };
  });
  const fragment = tgpu.fragmentFn({ out: d.vec4f })(() => {
    'use gpu';
    return d.vec4f(1);
  });
  const pipeline = root
    .pipe(blocks.inject())
    .pipe(live.inject())
    .createRenderPipeline({ vertex, fragment, targets: { format: 'rgba8unorm' } });
  return () => tgpu.resolve([pipeline]);
}

it('counts live rows per group in one kernel, dispatched up to the table span', async () => {
  const { root, log, blocks, live } = setup();
  await live.initAsync();
  const kernel = log.shaders.find((wgsl) => wgsl.includes('workgroupBarrier'))!;
  expect(vars(kernel)).toEqual([
    'var<storage, read>: array<BlockHost, 1000>',
    'var<storage, read>: array<u32, 32>',
    'var<storage, read_write>: array<atomic<u32>, 2>',
    'var<storage, read_write>: array<u32, 2000>',
    'var<uniform>: index',
    'var<workgroup>: array<atomic<u32>, 2>',
    'var<workgroup>: array<u32, 2>',
  ]);
  expect(kernel).toContain('if (Block_alive(i)) {');
  const dispatches = () =>
    recorded(log, () => {
      const pass = root.createCommandEncoder().beginComputePass();
      live.compact(pass);
      pass.end();
    }).filter((e) => e === 'dispatch').length;
  expect(dispatches()).toBe(1); // an empty table leaves only the counts to write
  for (let i = 0; i < 300; i++) blocks.add({ kind: i % 2 });
  expect(dispatches()).toBe(2);
});

it('writes each group’s draw, with firstInstance at its region only when asked', () => {
  const plain = setup();
  expect([...plain.args]).toEqual([6, 0, 0, 0, 0, 36, 0, 12, 4, 0]);
  plain.live.setDraw(0, { indexCount: 3 });
  expect([...plain.args.subarray(0, 5)]).toEqual([3, 0, 0, 0, 0]);

  // drawIndirect reads firstInstance from word 3, drawIndexedIndirect from word 4
  const { live, args } = setup(true);
  expect([...args]).toEqual([6, 0, 0, 0, 0, 36, 0, 12, 4, 1000]);
  live.setDraw(0, { vertexCount: 3, firstVertex: 9 });
  live.setDraw(1, { vertexCount: 3 });
  expect([...args]).toEqual([3, 0, 9, 0, 0, 3, 0, 0, 1000, 0]);
});

it('draws a group indexed or not, at its record, once something listed it', () => {
  const { root, live } = setup();
  const calls: string[] = [];
  const drawer = {
    drawIndirect: (_: unknown, offset: number) => calls.push(`draw ${offset}`),
    drawIndexedIndirect: (_: unknown, offset: number) => calls.push(`indexed ${offset}`),
  };
  expect(() => live.draw(drawer, 0)).toThrow('Record `compact(pass)`');
  const pass = root.createCommandEncoder().beginComputePass();
  live.compact(pass);
  pass.end();
  live.draw(drawer, 0);
  const cubes: lists.Draws = live.group(CUBE);
  cubes.draw(drawer);
  expect(calls).toEqual(['draw 0', 'indexed 20']);
});

it('maps instances to rows, baking the group offset in unless firstInstance places it', () => {
  const READS = [
    'var<storage, read>: array<BlockHost, 1000>',
    'var<storage, read>: array<u32, 2000>',
  ];
  const grouped = setup();
  const wgsl = drawing(grouped, (iid) => {
    'use gpu';
    return grouped.live.slot(CUBE, iid);
  })();
  expect([vars(wgsl), /1000u/.test(wgsl)]).toEqual([READS, true]);

  const placed = setup(true);
  const shared = drawing(placed, (iid) => {
    'use gpu';
    return placed.live.instanceSlot(iid);
  })();
  expect([vars(shared), /1000u/.test(shared)]).toEqual([READS, false]);

  const unplaced = setup();
  const reading = drawing(unplaced, (iid) => {
    'use gpu';
    return unplaced.live.instanceSlot(iid);
  });
  expect(reading).toThrow('`instanceSlot` needs live lists created with');
});

it('lets one kernel read two compactions, each through its own slots', () => {
  const { root, blocks, live } = setup();
  const cubes = lists.create(root, { ...blocks.live(), draws: [{ vertexCount: 36 }] });
  const out = root.createMutable(d.arrayOf(d.u32, 2));
  const kernel = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    out.$[0] = live.slot(CUBE, d.u32(0));
    out.$[1] = cubes.slot(0, d.u32(0));
  });
  const wgsl = tgpu.resolve([
    root
      .pipe(blocks.inject())
      .pipe(live.inject())
      .pipe(cubes.inject())
      .createComputePipeline({ compute: kernel }),
  ]);
  expect(wgsl).toContain('var<storage, read> live_slots: array<u32, 2000>;');
  expect(wgsl).toContain('var<storage, read> live_slots_1: array<u32, 1000>;');
  expect(wgsl).toContain('out[0i] = slot(1i, 0u);\n  out[1i] = slot_1(0i, 0u);');
});

it('rejects options the device or the groups cannot take', () => {
  const { root } = recordingRoot({ limits: { maxComputeWorkgroupsPerDimension: 4 } });
  expect(() => lists.create(root, { capacity: 4, firstInstance: true })).toThrow(
    /indirect-first-instance/,
  );
  const small = recordingRoot({ limits: { maxStorageBufferBindingSize: 8 } }).root;
  expect(() => lists.create(small, { capacity: 4 })).toThrow(
    /need 16 bytes.*`maxStorageBufferBindingSize` is 8 bytes/,
  );
  // `dispatch` covers only the rows a group lists, so a small workgroup size doesn't lower it
  lists.create(root, { capacity: 1024, workgroupSize: 16 }).destroy();
  expect(() => lists.create(root, { capacity: 1025 })).toThrow(
    "lists.create needs 5 workgroups along x for a `capacity` of 1025. The device's " +
      '`maxComputeWorkgroupsPerDimension` is 4. The largest capacity it allows is 1024.',
  );
  for (const length of [0, 257])
    expect(() => lists.create(root, { capacity: 4, draws: draws(length) })).toThrow(RangeError);
  for (const capacities of [[1], [1, -1], [0, 1], [1, 1.5]]) {
    expect(() =>
      lists.create(root, { mode: 'append', groups: 2, capacity: 10, capacities }),
    ).toThrow(RangeError);
  }
  expect(() => lists.create(root, { capacity: 10, workgroupSize: 257 })).toThrow(RangeError);

  // a scan's dispatch width is checked only when a consumer dispatches
  using live = lists.create(root, { capacity: 65, workgroupSize: 16, draws: draws(1) });
  const pass = root.createCommandEncoder().beginComputePass();
  live.compact(pass);
  live.group(0).draw({ drawIndirect() {}, drawIndexedIndirect() {} });
  expect(() => live.group(0).dispatch(pass)).toThrow('The largest capacity it allows is 64.');
  expect(() => live.dispatch(pass, 0)).toThrow('lists.create needs 5 workgroups');
  pass.end();
  // @ts-expect-error -- inject does not exempt the top-level options
  lists.create(root, { capacity: 8, inject() {}, typo: true }).destroy();
  // @ts-expect-error `span` needs `alive`, which marks the slots above it dead
  void ({ capacity: 8, span: () => 4 } satisfies lists.Options);
});

it('lists every slot without a live test, and keeps the capacity a list or table gave it', async () => {
  const { root, log } = recordingRoot();
  const every = lists.create(root, { capacity: 8, draws: [{ vertexCount: 3 }] });
  await every.initAsync();
  expect(log.shaders.find((wgsl) => wgsl.includes('workgroupBarrier'))).toContain(
    'if ((i < 8u)) {\n    group = 0u;',
  );
  const blocks = table.create(root, Block, { capacity: 300 });
  expect(lists.create(root, { ...blocks.live(), draws: [{ vertexCount: 3 }] }).capacity).toBe(300);
  const filtered = lists.create(root, {
    list: every.group(0),
    alive: (i) => {
      'use gpu';
      return (i & 1) === 0;
    },
  });
  expect(filtered.capacity).toBe(8);
  await filtered.initAsync();
});

it('appends into reserved groups that draw and dispatch without recording anything new', async () => {
  const { root, log } = recordingRoot();
  const scan = lists.create(root, { capacity: 16 });
  expect(scan.group(0)).toBe(scan.group(0));
  expect('draw' in scan.group(0) || 'append' in scan).toBe(false);
  const bins = lists.create(root, {
    mode: 'append',
    capacity: 64,
    capacities: [2, 3],
    draws: [{ vertexCount: 6 }, { indexCount: 7 }],
  });
  const selected: lists.Draws & lists.Dispatches = bins.group(1);
  expect([selected.capacity, bins.slots.dataType.elementCount, 'compact' in bins]).toEqual([
    3,
    5,
    false,
  ]);
  for (const bad of [-1, 0.5, 2]) expect(() => bins.group(bad)).toThrow(RangeError);
  await bins.initAsync();
  expect(log.shaders.some((s) => s.includes('workgroupBarrier'))).toBe(false);
  const pass = root.createCommandEncoder().beginComputePass();
  bins.finish(pass);
  const before = log.counts();
  selected.dispatch(pass);
  pass.end();
  const offsets: number[] = [];
  selected.draw({
    drawIndirect: () => offsets.push(-1),
    drawIndexedIndirect: (_, offset) => offsets.push(offset),
  });
  expect([offsets, log.counts()]).toEqual([[20], before]);
});
