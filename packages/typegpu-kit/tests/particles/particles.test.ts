import * as frames from '../../src/frames.ts';
import * as cameras from '../../src/cameras.ts';
import * as passes from '../../src/passes.ts';
import * as targets from '../../src/targets.ts';
import { offscreenSurface, recordingRoot } from '@typegpu/kit/testing';
import { std, type TgpuRoot } from 'typegpu';
import { describe, expect, it, vi } from 'vitest';
import * as particles from '../../src/particles/particles.ts';

const step = 1 / 60;

/** A canvas's passes, which draw into it alone. */
const canvasOf = (root: TgpuRoot, format: GPUTextureFormat = 'rgba16float') =>
  passes.create(root, { color: offscreenSurface(root, { width: 4, height: 3, format }) });

function setup(capacity = 256, options: Partial<particles.Options> = {}) {
  const recording = recordingRoot();
  const { root } = recording;
  const view = cameras.orbit(root, {
    size: { width: 4, height: 3 },
    target: [0, 0, 0],
    distance: 5,
  });
  const sparks = particles.create(root, { camera: view, capacity, step, ...options });

  return { recording, root, view, sparks };
}

describe('particles', () => {
  it('compiles a spawn, a step and live lists, and the draw each description adds', async () => {
    const { recording, sparks } = setup();
    await sparks.initAsync();
    expect(recording.log.pipelines).toBe(4);

    // A description's warm-up compiles its drawings' kernels too.
    const { log, root: second } = recordingRoot();
    const view = cameras.orbit(second, {
      size: { width: 4, height: 3 },
      target: [0, 0, 0],
      distance: 5,
    });
    const embers = particles.create(second, { camera: view, capacity: 4, step });
    const canvas = canvasOf(second);
    canvas.add(embers.drawing);
    await canvas.initAsync();
    expect(log.pipelines).toBe(5);
    expect(log.shaders.filter((code) => code.includes('@vertex'))).toHaveLength(1);
  });

  it('spawns queued bursts in one dispatch, each seeded by one `random` draw, then forgets them', () => {
    const random = vi.fn<() => number>().mockReturnValueOnce(0.375).mockReturnValueOnce(0.625);
    const { recording, root, sparks } = setup(256, { random });
    expect(sparks.burst({ count: 50, position: [1, 2, 3] })).toBe(true);
    expect(sparks.burst({ count: 30, position: [0, 0, 0], color: [1, 0.5, 0, 1] })).toBe(true);

    const frame = () => {
      const encoder = root.createCommandEncoder();
      const host = frames.manual();
      const batch = host.begin(encoder, 0);
      const pass = encoder.beginComputePass();
      sparks.spawn(pass, batch);
      pass.end();
      encoder.submit();
      host.settle(batch, 'submitted');
    };

    frame();
    expect(recording.log.events.filter((event) => event === 'dispatch')).toHaveLength(1);

    // Two records of 80 bytes, each starting with its position and then its count, with its seed
    // in word 18.
    const written = recording.log.writes.find((write) => write.size === 2 * 80)!;
    const bytes = recording.bytes(written.buffer);
    const words = new Uint32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
    const floats = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
    expect([...floats.subarray(0, 3)]).toEqual([1, 2, 3]);
    expect(words[3]).toBe(50);
    expect(words[20 + 3]).toBe(30);
    expect([floats[18], floats[20 + 18]]).toEqual([0.375, 0.625]);
    expect(random).toHaveBeenCalledTimes(2);

    frame();
    expect(recording.log.events.filter((event) => event === 'dispatch')).toHaveLength(1);
  });

  it('streams the particles its steps owe at a rate, carrying the fraction to the next spawn', () => {
    const { recording, root, sparks } = setup();
    const at: [number, number, number] = [0, 0, 0];
    const smoke = sparks.stream(45, { position: at });
    const queued: number[][] = [];

    for (const steps of [4, 3, 1, 0]) {
      const before = recording.log.writes.length;
      const encoder = root.createCommandEncoder();
      const host = frames.manual();
      const batch = host.begin(encoder, 0);
      const pass = encoder.beginComputePass();
      sparks.spawn(pass, batch);
      for (let i = 0; i < steps; i++) sparks.step(pass);
      pass.end();
      encoder.submit();
      host.settle(batch, 'submitted');
      // One record of 80 bytes: its position, then its count
      const write = recording.log.writes.slice(before).find((written) => written.size === 80);
      if (write) {
        const bytes = recording.bytes(write.buffer);
        const words = new Uint32Array(bytes.buffer, bytes.byteOffset, 4);
        queued.push([new Float32Array(bytes.buffer, bytes.byteOffset, 1)[0], words[3]]);
      }
      at[0] += 1;
      smoke.rate = 90;
    }

    // 3 owed by four steps at 45 a second, then 4.5 by three at 90, then 0.5 + 1.5 by one, each
    // from where the burst stood at its spawn
    expect(queued).toEqual([
      [1, 3],
      [2, 4],
      [3, 2],
    ]);
    expect(() => (smoke.rate = -1)).toThrow('a stream takes 0 or more particles a second');
  });

  it('trims bursts to its capacity, and refuses them past its capacity or its queue', () => {
    const { recording, root, view } = setup();
    const small = particles.create(root, { camera: view, capacity: 100, step, bursts: 3 });
    const at = [0, 0, 0] as const;

    expect(small.burst({ count: 80, position: at })).toBe(true);
    expect(small.burst({ count: 80, position: at })).toBe(true);
    expect(small.burst({ count: 1, position: at })).toBe(false);
    expect(small.burst({ count: 0, position: at })).toBe(false);
    expect(() => small.burst({ count: NaN, position: at })).toThrow(RangeError);

    const encoder = root.createCommandEncoder();
    const host = frames.manual();
    const batch = host.begin(encoder, 0);
    const pass = encoder.beginComputePass();
    small.spawn(pass, batch);
    pass.end();
    encoder.submit();
    host.settle(batch, 'submitted');

    // Two records of 80 bytes; the count is the fourth word of each.
    const written = recording.log.writes.find((write) => write.size === 2 * 80)!;
    const bytes = recording.bytes(written.buffer);
    const words = new Uint32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
    expect([words[3], words[20 + 3]]).toEqual([80, 20]);

    for (let i = 0; i < 3; i++) expect(small.burst({ count: 1, position: at })).toBe(true);
    expect(small.burst({ count: 1, position: at })).toBe(false);
  });

  it('reads the scene depth only when soft, and binds a new group only for a new depth texture', () => {
    const { recording, root, view, sparks } = setup();
    const screen = targets.create(
      root,
      { width: 4, height: 3 },
      {
        hdr: { format: 'rgba16float' },
        depth: { format: 'depth32float', sampled: true },
        other: { format: 'depth32float', sampled: true },
      },
    );
    screen.fit();
    const { output: next } = screen.other;
    let behind = screen.depth.output;
    const depth = {
      get output() {
        return behind;
      },
    };
    const smoke = particles.create(root, {
      camera: view,
      capacity: 64,
      step,
      blend: 'over',
      soft: { depth },
    });
    const scene = passes.create(root, {
      color: screen.hdr,
      depth: screen.depth,
      depthReadOnly: true,
    });
    scene.add(sparks.drawing, smoke.drawing);
    const frame = () => {
      smoke.burst({ count: 4, position: [0, 0, 0] });
      const encoder = root.createCommandEncoder();
      const host = frames.manual();
      const batch = host.begin(encoder, 0);
      const compute = encoder.beginComputePass();
      smoke.spawn(compute, batch);
      smoke.step(compute);
      sparks.compact(compute, 0);
      smoke.compact(compute, 0);
      compute.end();
      scene.record(encoder);
      encoder.submit();
      host.settle(batch, 'submitted');
    };

    frame();
    expect(recording.log.shaders.filter((code) => code.includes('texture_depth_2d'))).toEqual([
      expect.stringContaining('discard;'),
    ]);
    const steady = recording.log.counts();
    frame();
    expect(recording.log.counts()).toEqual(steady);

    behind = next;
    frame();
    expect(recording.log.counts()).toEqual({
      ...steady,
      views: steady.views + 1,
      bindGroups: steady.bindGroups + 1,
    });
  });

  it('orders the live list by `order` in `compact`, allocating nothing once warm', () => {
    const { recording, root, view } = setup();
    const smoke = particles.create(root, {
      camera: view,
      capacity: 256,
      step,
      order: (particle) => {
        'use gpu';
        const eye = cameras.current.$;
        return -std.dot(particle.position - eye.position, cameras.forwardOf(eye));
      },
    });
    const frame = () => {
      const encoder = root.createCommandEncoder();
      const compute = encoder.beginComputePass();
      smoke.compact(compute, 0);
      compute.end();
      encoder.submit();
    };

    frame();
    const steady = recording.log.counts();
    frame();
    expect(recording.log.counts()).toEqual(steady);
  });
});

it('keeps discarded bursts and retires only the submitted prefix across passes and views', () => {
  const { root, log, bytes } = recordingRoot();
  const host = frames.manual();
  using pool = particles.pool(root, { capacity: 16, step, bursts: 3 });
  const burst = (x: number) => pool.burst({ position: [x, 0, 0], count: 1 });
  const record = (time: number, expected: number[]) => {
    const frame = host.begin(root.createCommandEncoder(), time);
    const pass = frame.encoder.beginComputePass();
    const before = log.writes.length;
    pool.spawn(pass, frame);
    pass.end();
    const write = log.writes[before];
    expect(write.size).toBe(80 * expected.length);
    const floats = new Float32Array(bytes(write.buffer).slice().buffer);
    expect(expected.map((_, i) => floats[i * 20])).toEqual(expected);
    return frame;
  };
  burst(1);
  const a = record(0, [1]);
  burst(2);
  const second = a.encoder.beginComputePass();
  const before = log.writes.length;
  expect(() => pool.spawn(second, a.with({ dt: step }))).toThrow('second');
  expect(log.writes).toHaveLength(before);
  second.end();
  host.settle(a, 'discarded');
  const b = record(1, [1, 2]);
  burst(3);
  b.encoder.submit();
  host.settle(b, 'submitted');
  burst(4);
  const c = record(2, [3, 4]);
  c.encoder.submit();
  host.settle(c, 'submitted');
});
