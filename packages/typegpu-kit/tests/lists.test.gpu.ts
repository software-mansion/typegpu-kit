import { d, std } from 'typegpu';
import { expect, it } from 'vitest';
import * as frames from '../src/frames.ts';
import * as lists from '../src/lists.ts';
import * as rows from '../src/rows.ts';
import * as table from '../src/table.ts';
import { gpuRoot } from '@typegpu/kit/testing/dawn';

const Block = table.define('Block', { host: { kind: d.u32 } });

it('lists every live row once, in its group, across workgroups', async () => {
  const root = await gpuRoot();
  const capacity = 5000;
  const blocks = table.create(root, Block, { capacity });
  const live = lists.create(root, blocks.live(), {
    group: blocks.gpu.kind,
    draws: [{ vertexCount: 3 }, { vertexCount: 3 }, { indexCount: 6 }],
  });
  const ids = Array.from({ length: capacity }, (_, i) => blocks.add({ kind: i % 4 })); // 3 skips
  for (let i = 0; i < capacity; i += 3) blocks.remove(ids[i]);
  blocks.remove(ids[capacity - 1]); // shrinks the span
  const loop = frames.create(root, (frame) => {
    const pass = frame.encoder.beginComputePass();
    live.compact(pass);
    pass.end();
  });
  loop.run(0);
  loop.run(1); // the counts reset between frames
  const [args, slots] = await Promise.all([live.args.read(), live.slots.read()]);
  for (const g of [0, 1, 2]) {
    const listed = ids.flatMap((id, slot) => (blocks.has(id) && slot % 4 === g ? [slot] : []));
    expect(args[g * 5 + 1]).toBe(listed.length);
    expect(args[15 + g * 3]).toBe(Math.ceil(listed.length / 64));
    const held = slots.slice(g * capacity, g * capacity + listed.length);
    expect(held.toSorted((a, b) => a - b)).toEqual(listed);
  }
  expect([args[0], args[5], args[10]]).toEqual([3, 3, 6]);
  root.destroy();
});

it("lists one group in its source's order, across workgroups and at any fill", async () => {
  const root = await gpuRoot();
  const capacity = 1000;
  const blocks = table.create(root, Block, { capacity });
  const live = lists.create(root, blocks.live(), { draws: [{ vertexCount: 3 }] });
  const [group] = live.groups;
  const backwards = lists.create(root, {
    capacity,
    count: group.count,
    slot: (i) => {
      'use gpu';
      return group.slot(group.count() - 1 - i);
    },
  });
  const loop = frames.create(root, (frame) => {
    const pass = frame.encoder.beginComputePass();
    live.compact(pass);
    backwards.compact(pass);
    pass.end();
  });
  const ids = Array.from({ length: capacity }, () => blocks.add({}));
  for (const [now, keep] of [1, 3, 300, capacity].entries()) {
    ids.forEach((id, slot) => slot % keep !== 0 && blocks.has(id) && blocks.remove(id));
    loop.run(now);
    const [args, slots, turned] = await Promise.all([
      live.args.read(),
      live.slots.read(),
      backwards.slots.read(),
    ]);
    const listed = ids.flatMap((id, slot) => (blocks.has(id) ? [slot] : []));
    expect(args[1]).toBe(listed.length);
    expect(slots.slice(0, listed.length)).toEqual(listed);
    expect(turned.slice(0, listed.length)).toEqual(listed.toReversed());
  }
  root.destroy();
});

it('lists what kernels append from any branch, and visits a list, or a list of it, once a row', async () => {
  const root = await gpuRoot();
  const capacity = 1000;
  const live = lists.create(root, { capacity }, { groups: 2 });
  const listing = rows.each(root, { capacity: capacity / 2 }, (i) => {
    'use gpu';
    if (i % 3 === 0) live.append(0, i);
    else live.append(i % 2, i);
    // One row adds two, and a group no list has takes none
    if (i % 5 === 0) live.append(1, i + 500);
    live.append(lists.NONE, i);
  });
  const odd = live.groups[1];
  const some = lists.create(
    root,
    {
      ...odd,
      alive: (i) => {
        'use gpu';
        return i >= 500;
      },
    },
    { threads: 64 },
  );
  const marks = root.createMutable(d.arrayOf(d.atomic(d.u32), capacity));
  const mark = rows.each(root, odd, (i) => {
    'use gpu';
    std.atomicAdd(marks.$[i], 1);
  });
  const again = rows.each(root, some.groups[0], (i) => {
    'use gpu';
    std.atomicAdd(marks.$[i], 100);
  });
  const loop = frames.create(root, (frame) => {
    const pass = frame.encoder.beginComputePass();
    listing.dispatch(pass);
    live.finish(pass);
    mark.dispatch(pass);
    some.compact(pass);
    again.dispatch(pass);
    pass.end();
  });
  loop.run(0);
  loop.run(1);
  const expected = Array.from({ length: capacity }, (_, i) => {
    if (i >= 500) return i % 5 === 0 ? 202 : 0;
    return i % 3 !== 0 && i % 2 === 1 ? 2 : 0;
  });
  expect(await marks.read()).toEqual(expected);
  // A workgroup a row where a row takes 64 threads
  expect((await some.args.read())[5]).toBe(100);
  root.destroy();
});

it('holds the capacity of rows when more are appended, and lists none after an empty frame', async () => {
  const root = await gpuRoot();
  const bins = lists.create(root, { capacity: 70 }, { groups: 2 });
  const entries = root.createMutable(d.arrayOf(d.u32, 200));
  const filling = rows.each(root, { capacity: 200 }, (i) => {
    'use gpu';
    entries.$[i] = bins.append(1, i);
    if (bins.append(2, i) !== lists.NONE) entries.$[i] = 0;
  });
  let fill = true;
  const loop = frames.create(root, (frame) => {
    const pass = frame.encoder.beginComputePass();
    if (fill) filling.dispatch(pass);
    bins.finish(pass);
    pass.end();
  });
  loop.run(0);
  expect((await bins.args.read()).filter((_, i) => [1, 6, 10, 13].includes(i))).toEqual([
    0, 70, 0, 2,
  ]);
  const [taken, slots] = await Promise.all([entries.read(), bins.slots.read()]);
  const listed = taken.flatMap((entry, i) => (entry === lists.NONE ? [] : [[entry, i]]));
  expect(listed.length).toBe(70);
  expect(listed.every(([entry, i]) => slots[70 + entry!] === i)).toBe(true);
  fill = false;
  loop.run(1);
  expect((await bins.args.read()).filter((_, i) => [1, 6, 10, 13].includes(i))).toEqual([
    0, 0, 0, 0,
  ]);
  root.destroy();
});
