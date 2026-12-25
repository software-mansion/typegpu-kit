import { d, tgpu } from 'typegpu';
import { describe, expect, it } from 'vitest';
import * as cameras from '../src/cameras.ts';
import * as frames from '../src/frames.ts';
import * as picker from '../src/picker.ts';
import { recordingRoot } from '../src/testing.ts';
import { recorded } from './recorded.ts';

const settle = () => new Promise((resolve) => setTimeout(resolve, 0));

const position = () => {
  'use gpu';
  return d.vec3f();
};

function setup(options: Partial<picker.Options> = {}) {
  const recording = recordingRoot();
  const { root } = recording;
  const size = { width: 200, height: 100 };
  const view = cameras.orbit(root, { size, target: [0, 0, 0], distance: 5 });
  const places = root.createReadonly(d.arrayOf(d.vec3f, 100));
  const hits = picker.create(root, {
    camera: view,
    capacity: 100,
    size,
    position: (i) => {
      'use gpu';
      return d.vec3f(places.$[i]);
    },
    ...options,
  });

  return { recording, root, view, hits, size };
}

describe('picker', () => {
  it('picks in one dispatch a pass, at the second point, the latest size and the first span', () => {
    let spans = 0;
    const { recording, root, hits, size } = setup({ span: () => 70 + spans++ });
    Object.assign(size, { width: 400, height: 200, pixelRatio: 2 });
    const writes = recording.log.writes.length;

    const encoder = root.createCommandEncoder();
    const pass = encoder.beginComputePass();
    hits.pick(pass, 0.25, 0.25);
    hits.pick(pass, 0.75, 0.5);
    pass.end();
    encoder.submit();

    expect(recording.log.pipelines).toBe(1);
    expect(recording.log.events.filter((event) => event === 'dispatch')).toHaveLength(1);
    expect(recording.log.writes.slice(writes).map((write) => write.size)).toEqual([24, 4, 24, 4]);
    const pointer = recording.bytes(recording.log.writes.at(-2)!.buffer).slice().buffer;
    expect([...new Float32Array(pointer, 0, 5)]).toEqual([0.75, 0.5, 400, 200, 2]);
    expect(new Uint32Array(pointer)[5]).toBe(70);

    const kernel = recording.log.shaders.at(-1)!;
    expect(kernel).toMatch(/let at = \(\w+\.at \* \(\*pixels\)\);/);
    expect(kernel).toMatch(/if \(\(gap > \(\(\w+\.reach \* ratio\) \+ across\)\)\)/);
  });

  it('clears the key without a dispatch for an empty span, and keeps another within its slots', () => {
    let span = 0;
    const { recording, root, hits } = setup({ span: () => span });
    const pass = root.createCommandEncoder().beginComputePass();
    hits.pick(pass, 0, 0);
    expect(recording.log.writes.at(-1)!.size).toBe(4);
    expect(recording.log.events).not.toContain('dispatch');

    const kept = [-1, 70.5, 101, NaN].map((given) => {
      span = given;
      hits.pick(root.createCommandEncoder().beginComputePass(), 0, 0);
      const pointer = recording.bytes(recording.log.writes.at(-2)!.buffer).slice().buffer;
      return new Uint32Array(pointer)[5];
    });
    expect(kept).toEqual([0, 70, 100, 0]);
  });

  it('creates nothing in a steady frame that picks and reads', () => {
    const { recording, hits } = setup({ hz: 30 });
    const loop = frames.create(recording.root, (frame) => {
      const pass = frame.encoder.beginComputePass();
      hits.pick(pass, 0.05, 0.1);
      pass.end();
      hits.result.capture(frame);
    });

    loop.run(0);
    loop.run(0.1);
    const before = recording.log.counts();

    loop.run(0.2);
    loop.run(0.3);
    expect(recording.log.counts()).toEqual(before);
  });

  it('copies a tap without hz in the frame that picked, and in no other', async () => {
    const { recording, hits } = setup();
    let tap: [number, number] | undefined;
    const loop = frames.create(recording.root, (frame) => {
      const pass = frame.encoder.beginComputePass();
      if (tap) hits.pick(pass, ...tap);
      pass.end();
      hits.result.capture(frame);
      tap = undefined;
    });
    const copies = () => recording.log.events.filter((event) => event === 'copy-buffer').length;

    loop.run(0);
    tap = [0.5, 0.5];
    loop.run(0.1);
    expect(copies()).toBe(1);

    await settle();
    loop.run(0.2);
    loop.run(0.3);
    expect(copies()).toBe(1);
    expect(hits.result.take()).toBeNull();
    expect(hits.result.latestFrame).toBe(1);
  });

  it('copies at the rate with hz, though it picks every frame', () => {
    const { recording, hits } = setup({ hz: 5 });
    const loop = frames.create(recording.root, (frame) => {
      const pass = frame.encoder.beginComputePass();
      hits.pick(pass, 0.05, 0.1);
      pass.end();
      hits.result.capture(frame);
    });

    for (let i = 0; i < 6; i++) loop.run(i / 30);
    expect(recording.log.events.filter((event) => event === 'copy-buffer')).toHaveLength(1);
  });

  it('clears the key without a dispatch, and settles the readback to null', async () => {
    const { recording, root, hits } = setup({ hz: 1 });
    const loop = frames.create(root, (frame) => hits.result.capture(frame));
    loop.run(0);
    await settle();
    const events = await recorded(recording.log, async () => {
      hits.clear();
      loop.run(0.1);
      await settle();
    });

    const cleared = recording.log.writes.at(-1)!;
    expect([...new Uint32Array(recording.bytes(cleared.buffer).slice().buffer)]).toEqual([
      picker.none,
    ]);
    expect(events).not.toContain('dispatch');
    expect(events).toContain('copy-buffer');
    expect(hits.result.latestFrame).toBe(1);
    expect(hits.result.latest).toBeNull();
  });

  it('lets another kernel act on the pick through its inject', async () => {
    const { recording, root, hits } = setup();
    const marked = root.createMutable(d.u32);
    const mark = tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      if (hits.found() !== picker.none) marked.$ = hits.found();
    });

    await root.pipe(hits.inject()).createComputePipeline({ compute: mark }).initAsync();
    expect(recording.log.shaders.at(-1)).toMatch(/var<storage, read> \w+: u32/);
  });

  it('refuses a capacity it cannot index', () => {
    const { root, view, size } = setup();

    expect(() => picker.create(root, { camera: view, capacity: 0, size, position })).toThrow(
      RangeError,
    );
    expect(() =>
      picker.create(root, { camera: view, capacity: 2 ** 24 + 1, size, position }),
    ).toThrow('picker.create: `capacity` takes a whole number from 1 to 2^24, got 16777217.');

    const small = recordingRoot({ limits: { maxComputeWorkgroupsPerDimension: 4 } }).root;
    const near = cameras.orbit(small, { size, target: [0, 0, 0], distance: 5 });
    expect(() => picker.create(small, { camera: near, capacity: 257, size, position })).toThrow(
      'The largest capacity it allows is 256.',
    );
  });
});

it('picks through a defined view and retries a discarded manual capture', async () => {
  const { root, log } = recordingRoot();
  const size = { width: 100, height: 100 };
  const camera = cameras.orbit(root, { size, target: [0, 0, 0], distance: 5 });
  const view = cameras.define({
    current: () => {
      'use gpu';
      return camera.uniform.$;
    },
  });
  const hits = picker.create(root, { camera: view, size, position, capacity: 1 });
  const host = frames.manual();
  const result = hits.result.next();
  for (const outcome of ['discarded', 'submitted'] as const) {
    const frame = host.begin(root.createCommandEncoder(), 0);
    const pass = frame.encoder.beginComputePass();
    hits.pick(pass, 0.5, 0.5);
    pass.end();
    hits.result.capture(frame);
    if (outcome === 'submitted') frame.encoder.submit();
    host.settle(frame, outcome);
  }
  await expect(result).resolves.toBeNull();
  expect(log.events.filter((e) => e === 'copy-buffer')).toHaveLength(2);
});

it('skips empty surfaces without resetting the key or recording a pick', () => {
  const { root, hits, size, recording } = setup();
  const pass = root.createCommandEncoder().beginComputePass();
  const writes = recording.log.writes.length;
  for (const [width, height] of [
    [0, 1],
    [1, 0],
    [-1, 3],
  ]) {
    Object.assign(size, { width, height });
    hits.pick(pass, 0.5, 0.5);
  }
  pass.end();
  expect(recording.log.writes).toHaveLength(writes);
  expect(recording.log.events).not.toContain('dispatch');
});

it('repeats a discarded tap before retrying the copy, once per attempt', () => {
  const { root, hits, recording } = setup({ span: () => 1 });
  const host = frames.manual();
  for (let i = 0; i < 4; i++) {
    const frame = host.begin(root.createCommandEncoder(), i);
    if (i === 0) {
      const pass = frame.encoder.beginComputePass();
      hits.pick(pass, 0.5, 0.5);
      pass.end();
    }
    hits.result.capture(frame);
    if (i >= 2) frame.encoder.submit();
    host.settle(frame, i >= 2 ? 'submitted' : 'discarded');
  }
  expect(
    recording.log.events.filter((event) => event === 'dispatch' || event === 'copy-buffer'),
  ).toEqual(Array.from({ length: 3 }, () => ['dispatch', 'copy-buffer']).flat());
});
