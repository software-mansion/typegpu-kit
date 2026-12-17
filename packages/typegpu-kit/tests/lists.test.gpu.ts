import { d, tgpu } from 'typegpu';
import { expect, it } from 'vitest';
import * as frames from '../src/frames.ts';
import * as lists from '../src/lists.ts';
import * as table from '../src/table.ts';
import { gpuRoot } from '@typegpu/kit/testing/dawn';

const Block = table.define('Block', { host: { kind: d.u32 } });
/** Multiples of 3 list in group 0, other odd rows in group 1, the rest nowhere. */
const groupOf = (i: number) => (i % 3 === 0 ? 0 : i % 2 === 1 ? 1 : 2);

it('lists every live row once, in its group, across workgroups', async () => {
  const root = await gpuRoot();
  const capacity = 5000;
  const blocks = table.create(root, Block, { capacity });
  const live = lists.create(root, {
    capacity,
    alive: Block.alive.pipe(blocks.inject()),
    group: Block.kind.pipe(blocks.inject()),
    draws: [{ vertexCount: 3 }, { vertexCount: 3 }, { indexCount: 6 }],
  });
  const ids = Array.from({ length: capacity }, (_, i) => blocks.add({ kind: i % 4 })); // 3 skips
  for (let i = 0; i < capacity; i += 3) blocks.remove(ids[i]);
  blocks.remove(ids[capacity - 1]); // shrinks the span
  const loop = frames.create(root, (frame) => {
    blocks.flush();
    const pass = frame.encoder.beginComputePass();
    live.compact(pass);
    pass.end();
  });
  loop.run(0);
  loop.run(1); // the counts reset between frames
  const [args, slots] = await Promise.all([live.args.read(), live.slots.read()]);
  const expected = [0, 1, 2].map((g) =>
    ids
      .map((id, slot) => ({ id, slot }))
      .filter(({ id, slot }) => blocks.has(id) && slot % 4 === g)
      .map(({ slot }) => slot),
  );
  for (const [g, rows] of expected.entries()) {
    expect(args[g * 5 + 1]).toBe(rows.length);
    const listed = slots.slice(g * capacity, g * capacity + rows.length).toSorted((a, b) => a - b);
    expect(listed).toEqual(rows);
  }
  expect([args[0], args[2], args[3], args[5], args[10]]).toEqual([3, 0, 0, 3, 6]);
  root.destroy();
});

it('lists the rows a kernel of its own lists, and dispatches a kernel over each one once', async () => {
  const root = await gpuRoot();
  const capacity = 1000;
  const live = lists.create(root, { capacity, groups: 2 });
  const listing = tgpu.computeFn({
    workgroupSize: [64],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const i = gid.x;
    let group = d.u32(2);
    if (i < capacity && i % 3 === 0) group = 0;
    else if (i < capacity && i % 2 === 1) group = 1;
    live.list(group, i);
  });
  const lister = root.createComputePipeline({ compute: listing });
  const marks = root.createBuffer(d.arrayOf(d.u32, capacity)).$usage('storage');
  const marked = marks.as('mutable');
  const mark = tgpu.computeFn({
    workgroupSize: [64],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= live.count(1)) return;
    marked.$[live.slot(1, gid.x)] += 1;
  });
  const marker = root.createComputePipeline({ compute: mark });
  const loop = frames.create(root, (frame) => {
    const pass = frame.encoder.beginComputePass();
    pass.setPipeline(lister);
    pass.dispatchWorkgroups(Math.ceil(capacity / 64));
    live.finish(pass);
    pass.setPipeline(marker);
    live.dispatch(pass, 1);
    pass.end();
  });
  loop.run(0);
  loop.run(1); // the counts reset between listings
  const [counts, args] = await Promise.all([marks.read(), live.args.read()]);
  const sizes = [0, 1].map((g) => counts.filter((_, i) => groupOf(i) === g).length);
  expect([args[1], args[6]]).toEqual(sizes);
  expect(counts).toEqual(counts.map((_, i) => (groupOf(i) === 1 ? 2 : 0)));
  root.destroy();
});

it('draws every group from one pipeline with firstInstance', async () => {
  const root = await gpuRoot({ features: ['indirect-first-instance'] });
  const capacity = 64;
  const blocks = table.create(root, Block, { capacity });
  const live = lists.create(root, {
    capacity,
    alive: Block.alive.pipe(blocks.inject()),
    group: Block.kind.pipe(blocks.inject()),
    draws: [{ vertexCount: 1 }, { indexCount: 1 }],
    firstInstance: true,
  });
  const ids = Array.from({ length: 50 }, (_, i) => blocks.add({ kind: i % 3 })); // kind 2 skips
  blocks.remove(ids[4]);
  blocks.remove(ids[7]);
  // Each instance draws one point in a pixel of its own, and its fragment marks its row.
  const hits = root.createMutable(d.arrayOf(d.u32, capacity));
  const vertex = tgpu.vertexFn({
    in: { iid: d.builtin.instanceIndex },
    out: { position: d.builtin.position, slot: d.interpolate('flat', d.u32) },
  })(({ iid }) => {
    'use gpu';
    const slot = live.instanceSlot(iid);
    const x = ((d.f32(slot) + 0.5) / capacity) * 2 - 1;
    return { position: d.vec4f(x, 0, 0, 1), slot };
  });
  const fragment = tgpu.fragmentFn({
    in: { slot: d.interpolate('flat', d.u32) },
    out: d.vec4f,
  })(({ slot }) => {
    'use gpu';
    hits.$[slot] = Block.kind(slot) + 1;
    return d.vec4f(1);
  });
  const pipeline = root
    .pipe(blocks.inject())
    .pipe(live.inject())
    .createRenderPipeline({
      vertex,
      fragment,
      targets: { format: 'rgba8unorm' },
      primitive: { topology: 'point-list' },
    })
    .withIndexBuffer(root.createBuffer(d.arrayOf(d.u32, 1), [0]).$usage('index'));
  const target = root.createTexture({ size: [capacity, 1], format: 'rgba8unorm' }).$usage('render');
  const loop = frames.create(root, (frame) => {
    blocks.flush();
    const compute = frame.encoder.beginComputePass();
    live.compact(compute);
    compute.end();
    const pass = frame.encoder.beginRenderPass({ colorAttachments: { view: target } });
    pass.setPipeline(pipeline);
    live.draw(pass, 0);
    live.draw(pass, 1);
    pass.end();
  });
  loop.run(0);
  const marked = await hits.read();
  const expected = Array.from({ length: capacity }, (_, slot) =>
    slot < 50 && blocks.has(ids[slot]!) && slot % 3 < 2 ? (slot % 3) + 1 : 0,
  );
  expect([...marked]).toEqual(expected);
  root.destroy();
});

it('publishes divergent bounded appends, high slots, overflow and empty groups', async () => {
  const root = await gpuRoot();
  const bins = lists.create(root, {
    mode: 'append',
    capacity: 1001,
    capacities: [2, 3, 1],
    workgroupSize: 2,
    draws: [{ vertexCount: 4 }, { indexCount: 7 }, { vertexCount: 3 }],
  });
  const exact = bins.group(1);
  const scatter = tgpu.computeFn({ workgroupSize: [8], in: { gid: d.builtin.globalInvocationId } })(
    ({ gid }) => {
      'use gpu';
      if (gid.x % 2 === 0) bins.append(0, gid.x);
      if (gid.x < 3) bins.append(1, 1000 - gid.x);
      bins.append(2, 1001);
      bins.append(3, 0);
    },
  );
  const publish = root.createComputePipeline({ compute: scatter });
  const result = root.createMutable(d.arrayOf(d.u32, 5));
  const read = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    result.$[0] = bins.overflow(0);
    result.$[1] = exact.count();
    result.$[2] = exact.instanceSlot(d.u32(0));
    result.$[3] = exact.slot(d.u32(1));
    result.$[4] = bins.slot(1, d.u32(2));
  });
  const inspect = root.createComputePipeline({ compute: read });
  const loop = frames.create(root, (frame) => {
    const cp = frame.encoder.beginComputePass();
    if (frame.index !== 1) {
      cp.setPipeline(publish);
      cp.dispatchWorkgroups(1);
    }
    if (frame.index === 2) bins.reset(cp);
    cp.end();
    if (frame.index === 3) bins.clear(frame);
    const finish = frame.encoder.beginComputePass();
    bins.finish(finish);
    if (frame.index === 0) {
      finish.setPipeline(inspect);
      finish.dispatchWorkgroups(1);
    }
    finish.end();
  });
  loop.run(0);
  expect(await bins.args.read()).toEqual([4, 2, 0, 0, 0, 7, 3, 0, 0, 0, 3, 0, 0, 0, 0, 2, 0, 0]);
  expect(await bins.dispatches.read()).toEqual([1, 1, 1, 2, 1, 1, 0, 1, 1]);
  const values = await result.read();
  expect(values.slice(0, 2)).toEqual([2, 3]);
  expect(values.slice(2).toSorted((a, b) => a - b)).toEqual([998, 999, 1000]);
  for (const tick of [1, 2, 3]) {
    loop.run(tick);
    expect(await bins.args.read()).toEqual([4, 0, 0, 0, 0, 7, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0]);
    expect(await bins.dispatches.read()).toEqual([0, 1, 1, 0, 1, 1, 0, 1, 1]);
  }
  root.destroy();
});
