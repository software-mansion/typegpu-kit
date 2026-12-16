import { d, tgpu } from 'typegpu';
import { describe, expect, expectTypeOf, it } from 'vitest';
import { type LoopFrame } from '../src/frames.ts';
import * as frames from '../src/frames.ts';
import * as readback from '../src/readback.ts';
import { type Readback } from '../src/readback.ts';
import { recordingRoot } from '../src/testing.ts';

const settle = () => new Promise((resolve) => setTimeout(resolve, 0));
const DESTROYED = 'The readback was destroyed.';

function setup(options: readback.Options = {}, after?: (frame: LoopFrame) => void) {
  const { root, log, bytes } = recordingRoot();
  const counts = root.createBuffer(d.arrayOf(d.u32, 4)).$usage('storage');
  counts.write([1, 2, 3, 4]);
  const probe = readback.create(root, counts, options);
  const loop = frames.create(root, (frame) => {
    probe.capture(frame);
    after?.(frame);
  });
  const count = (event: string) => log.events.filter((e) => e === event).length;
  return { root, log, bytes, counts, probe, loop, copies: () => count('copy-buffer'), count };
}

it('keeps its rate through jittering frame times, handing the latest value over once', async () => {
  const { counts, probe, loop, copies } = setup({ hz: 30 });
  let time = 0;
  for (let i = 0; i < 60; i++) {
    if (i === 58) counts.write([9, 9, 9, 9]);
    loop.run(time);
    time += i % 2 ? 0.0168 : 0.0165;
    await settle();
  }
  expect([copies(), probe.latestFrame, probe.take(), probe.take()]).toEqual([
    30,
    58,
    [9, 9, 9, 9],
    undefined,
  ]);
  probe.reset();
  expect([probe.latest, probe.latestFrame]).toEqual([undefined, -1]);
});

it('skips a full staging ring and keeps a request pending until a slot frees', async () => {
  const { probe, loop, copies } = setup({ hz: 1000, staging: 2 });
  loop.run(0);
  loop.run(0.001); // both staging buffers are now mapping
  probe.request();
  loop.run(0.001); // skipped: nothing is free
  expect(copies()).toBe(2);
  await settle();
  loop.run(0.001); // the same time, so the rate isn't due; the request is
  loop.run(0.002); // the rate alone fills the ring again
  loop.run(0.003); // skipped with no request waiting
  expect(copies()).toBe(4);
});

it('copies once for each request or promise, at the next capture whose encoder submits', async () => {
  let mode: 'send' | 'drop' | 'early' = 'send';
  const { probe, loop, copies } = setup({}, (frame) => {
    probe.capture(frame); // a frame records one copy
    if (mode === 'early') frame.submit();
    if (mode !== 'send') throw new Error('recording failed');
  });
  loop.run(0);
  expect(copies()).toBe(0);
  probe.request();
  loop.run(1);
  loop.run(2);
  await settle();
  expect([copies(), probe.latestFrame, probe.take()]).toEqual([1, 1, [1, 2, 3, 4]]);
  const value = probe.next();
  mode = 'drop';
  expect(() => loop.run(3)).toThrow('recording failed');
  mode = 'early';
  expect(() => loop.run(3)).toThrow('recording failed');
  await expect(value).resolves.toEqual([1, 2, 3, 4]);
  expect(copies()).toBe(3);
});

it('retries a discarded copy at once, but keeps its rate after a reset', () => {
  let fail = true;
  const { probe, loop, copies } = setup({ hz: 10 }, () => {
    if (fail) throw new Error('recording failed');
  });
  for (const [time, reset, copied] of [
    [0, false, 2],
    [0.1, true, 3],
  ] as const) {
    fail = true;
    expect(() => loop.run(time)).toThrow('recording failed');
    fail = false;
    if (reset) probe.reset();
    loop.run(time + 0.02);
    expect(copies()).toBe(copied);
  }
});

it('never reuses a live encoder’s staging buffer in a nested capture', async () => {
  const { root, probe, loop, copies } = setup({ staging: 2 }, () => {
    probe.request();
    const host = frames.manual();
    const inner = host.begin(root.createCommandEncoder(), 0);
    probe.capture(inner);
    probe.request();
    frames.create(root, (frame) => probe.capture(frame)).run(0); // skipped: nothing is free
    host.settle(inner, 'discarded');
  });
  const first = probe.next();
  loop.run(0);
  expect(copies()).toBe(2);
  await expect(first).resolves.toEqual([1, 2, 3, 4]);
});

it('settles nested captures independently and keeps the reset boundary of each host', async () => {
  const { root, probe, copies } = setup({ staging: 2 });
  const [a, b] = [frames.manual(), frames.manual()];
  const outer = a.begin(root.createCommandEncoder(), 0);
  probe.reset(outer);
  const first = probe.next();
  probe.capture(outer);
  const inner = b.begin(root.createCommandEncoder(), 0);
  probe.reset(inner);
  const second = probe.next();
  probe.capture(inner);
  b.settle(inner, 'discarded');
  probe.capture(outer.with({ dt: 1 }));
  expect(copies()).toBe(2);
  outer.encoder.submit();
  a.settle(outer, 'submitted');
  await expect(first).resolves.toEqual([1, 2, 3, 4]);
  const retry = b.begin(root.createCommandEncoder(), 1);
  probe.capture(retry);
  retry.encoder.submit();
  b.settle(retry, 'submitted');
  await expect(second).resolves.toEqual([1, 2, 3, 4]);
  expect(copies()).toBe(3);
});

it('applies a reset with a frame at its submit, and keeps the copy made after it', async () => {
  const { root, counts, probe, loop } = setup();
  const old = probe.next();
  loop.run(0); // copies [1, 2, 3, 4]
  counts.write([5, 6, 7, 8]);
  probe.request();
  let fail = true;
  const resetting = frames.create(root, (frame) => {
    probe.reset(frame);
    probe.capture(frame);
    if (fail) throw new Error('dropped');
  });
  expect(() => resetting.run(0)).toThrow('dropped');
  fail = false;
  resetting.run(0);
  await settle();
  expect(probe.take()).toEqual([5, 6, 7, 8]);
  loop.run(1); // the promise whose copy the reset dropped waits for this capture
  await expect(old).resolves.toEqual([5, 6, 7, 8]);
});

it('reads buffers and ranges together after a manual host retries a discard', async () => {
  const { root, log } = recordingRoot();
  const count = root.createBuffer(d.u32, 3);
  const position = root.createBuffer(d.vec3f, d.vec3f(1, 2, 3));
  const source = root.createBuffer(d.arrayOf(d.f32, 4), [1, 2, 3, 4]);
  const row = { source, as: Float32Array, offset: 4, size: 8 };
  const probe = readback.batch(root, { count, position, row }, { staging: 1 });
  expectTypeOf(probe).toEqualTypeOf<
    Readback<{ count: number; position: d.v3f; row: Float32Array<ArrayBuffer> }>
  >();
  const first = probe.next();
  const host = frames.manual();
  const dropped = host.begin(root.createCommandEncoder(), 0);
  probe.capture(dropped);
  host.settle(dropped, 'discarded');
  const encoder = root.createCommandEncoder();
  const frame = host.begin(encoder, 1);
  probe.capture(frame);
  encoder.submit();
  await settle();
  expect(probe.latest).toBeUndefined();
  host.settle(frame, 'submitted');
  expect(await first).toEqual({
    count: 3,
    position: d.vec3f(1, 2, 3),
    row: new Float32Array([2, 3]),
  });
  expect(log.events.filter((e) => e === 'copy-buffer')).toHaveLength(6);
});

it('rejects reads on destroy, and fails the reads of a copy whose decode throws', async () => {
  const { probe, loop, copies } = setup({ hz: 10 });
  const captured = probe.next();
  loop.run(0);
  const waiting = probe.next();
  probe.destroy();
  for (const read of [captured, waiting, probe.next()])
    await expect(read).rejects.toThrow(DESTROYED);
  loop.run(1);
  expect(copies()).toBe(1);

  const { root } = recordingRoot();
  let broken = true;
  const decoded = readback.create(root, root.createBuffer(d.u32).$usage('storage'), {
    staging: 1,
    decode: (count) => {
      if (broken) throw new Error('bad count');
      return count;
    },
  });
  const decoding = frames.create(root, (frame) => decoded.capture(frame));
  const first = decoded.next();
  decoding.run(0);
  await expect(first).rejects.toThrow('bad count');
  broken = false;
  const second = decoded.next(); // its one staging buffer is free again
  decoding.run(1);
  await expect(second).resolves.toBe(0);
});

it('types a read as the buffer’s value, its bytes, or what decode returns', async () => {
  const { root, counts, probe } = setup();
  expectTypeOf(probe).toEqualTypeOf<Readback<number[]>>();
  expectTypeOf(readback.create(root, counts, { decode: (values) => values.length })).toEqualTypeOf<
    Readback<number>
  >();
  // @ts-expect-error without decode, a read is the buffer's value
  const wrong: Readback<string> = readback.create(root, counts);
  void wrong;
  const raw = readback.create(root, counts, { bytes: true });
  expectTypeOf(raw).toEqualTypeOf<Readback<ArrayBuffer>>();
  // @ts-expect-error without decode, a read of bytes is an ArrayBuffer
  readback.create<typeof counts.dataType, string>(root, counts, { bytes: true });
  const declared: readback.BytesOptions = { bytes: true };
  expectTypeOf(readback.create(root, counts, declared)).toEqualTypeOf<Readback<ArrayBuffer>>();
  const unsure: readback.BytesOptions<string> = { bytes: true, decode: () => '' };
  // @ts-expect-error a decode the type leaves optional can't promise a string
  readback.create(root, counts, unsure);

  const words = readback.create(root, counts, {
    bytes: true,
    decode: (bytes) => new Uint32Array(bytes).slice(2),
  });
  const middle = readback.create(root, counts, { bytes: true, offset: 4, size: 8 });
  frames
    .create(root, (frame) =>
      [raw, words, middle].forEach((each) => {
        each.request();
        each.capture(frame);
      }),
    )
    .run(0);
  await settle();
  expect([...new Uint32Array(raw.latest!)]).toEqual([1, 2, 3, 4]);
  expect([...words.latest!]).toEqual([3, 4]);
  expect([...new Uint32Array(middle.latest!)]).toEqual([2, 3]); // its staging holds only the range
});

it('rejects empty rings, zero rates, bad ranges and counter names', () => {
  const { root } = recordingRoot();
  const counts = root.createBuffer(d.u32).$usage('storage');
  const rows = root.createBuffer(d.arrayOf(d.u32, 4));
  const usage = GPUBufferUsage.COPY_SRC;
  const short = root.createBuffer(
    d.arrayOf(d.u16, 3),
    root.device.createBuffer({ size: 6, usage }),
  );
  expect(() => readback.create(root, short)).toThrow('6-byte buffer');
  for (const bad of [
    () => readback.create(root, counts, { staging: 0 }),
    () => readback.create(root, counts, { hz: 0 }),
    () => readback.create(root, counts, { bytes: true, offset: 2 }),
    () => readback.create(root, counts, { bytes: true, size: 8 }),
    () => readback.create(root, rows, { as: Float64Array, offset: 4, size: 8 }),
    () => readback.batch(root, {}),
    () => readback.counters(root, []),
  ])
    expect(bad).toThrow(RangeError);
  expect(() => readback.counters(root, ['hit', 'hit'])).toThrow(
    'readback.counters requires at least one name, with no duplicates. Got hit, hit.',
  );
});

function setupCounters() {
  const recording = recordingRoot();
  const { root } = recording;
  const contacts = readback.counters(root, ['stomps', 'hurts'], { hz: 60 });
  const loop = frames.create(root, (frame) => contacts.capture(frame));
  // The GPU never runs here, so tests write the counters it would add to.
  const stored = recording.bytes(root.unwrap(contacts.buffer));
  const count = (stomps: number, hurts: number) =>
    new Uint32Array(stored.buffer, stored.byteOffset, 2).set([stomps, hurts]);
  let time = 0;
  const run = async () => {
    loop.run(time);
    time += 1 / 60;
    await settle();
  };
  return { recording, root, contacts, count, run };
}

describe('counters', () => {
  it('reports what each counter gained since the last take, across a u32 wrap', async () => {
    const { recording, contacts, count, run } = setupCounters();
    expectTypeOf(contacts.take()).toEqualTypeOf<readback.Counts<'stomps' | 'hurts'> | undefined>();
    expect(contacts.take()).toBeUndefined();
    count(3, 1);
    await run();
    expect([contacts.take(), contacts.take()]).toEqual([{ stomps: 3, hurts: 1 }, undefined]);
    count(0xfffffffe, 1);
    await run();
    contacts.take();
    const before = recording.log.counts();
    count(3, 1);
    await run();
    expect([contacts.take(), contacts.latest]).toEqual([
      { stomps: 5, hurts: 0 },
      { stomps: 3, hurts: 1 },
    ]);
    expect(recording.log.counts()).toEqual(before);
  });

  it('starts again from 0 once a clear submits, counting a capture made after it', async () => {
    const { root, contacts, count, run } = setupCounters();
    count(9, 9);
    await run();
    contacts.take();
    let discard = true;
    const clearing = frames.create(root, (frame) => {
      contacts.clear(frame);
      contacts.capture(frame);
      if (discard) throw new Error('dropped');
    });
    expect(() => clearing.run(0)).toThrow('dropped');
    count(12, 9);
    await run();
    expect(contacts.take()).toEqual({ stomps: 3, hurts: 0 });
    discard = false;
    clearing.run(1);
    clearing.run(2);
    expect(contacts.latest).toBeUndefined();
    await settle();
    expect(contacts.take()).toEqual({ stomps: 0, hurts: 0 });
  });

  it('clears frame counters once a tick, across views and a retried discard', async () => {
    const { root, bytes, log } = recordingRoot();
    const tally = readback.counters(root, ['hit'], { per: 'frame', staging: 1 });
    const stored = new Uint32Array(bytes(tally.buffer).buffer);
    stored[0] = 7;
    const host = frames.manual();
    for (const outcome of ['discarded', 'submitted'] as const) {
      const frame = host.begin(root.createCommandEncoder(), 0);
      tally.capture(frame);
      tally.capture(frame.with({ dt: 1 }));
      if (outcome === 'submitted') frame.encoder.submit();
      host.settle(frame, outcome);
      await settle();
      expect(tally.take()).toEqual(outcome === 'submitted' ? { hit: 7 } : undefined);
    }
    expect(stored[0]).toBe(0);
    expect(log.events.filter((e) => e === 'clear-buffer')).toHaveLength(2);
    expect(log.events.filter((e) => e === 'copy-buffer')).toHaveLength(2);
  });

  it('lets a kernel add to a counter by name through its inject', async () => {
    const { recording, root, contacts } = setupCounters();
    const kernel = tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      contacts.add.hurts(2);
    });
    await root.pipe(contacts.inject()).createComputePipeline({ compute: kernel }).initAsync();
    const wgsl = recording.log.shaders.at(-1)!;
    expect(wgsl).toMatch(/var<storage, read_write> \w+: array<atomic<u32>, 2>/);
    expect(wgsl).toMatch(/fn add\(amount: i32\) {\s+atomicAdd\(&\w+\[1i\], u32\(amount\)\);/);
  });
});
