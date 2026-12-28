import { d, tgpu } from 'typegpu';
import { expect, it } from 'vitest';
import * as frames from '../src/frames.ts';
import * as passes from '../src/passes.ts';
import * as pipelines from '../src/pipelines.ts';
import * as bloom from '../src/post/bloom.ts';
import * as profiler from '../src/profiler.ts';
import * as readback from '../src/readback.ts';
import { join, scope } from '../src/scope.ts';
import * as table from '../src/table.ts';
import * as targets from '../src/targets.ts';
import { recordingRoot } from '../src/testing.ts';

const size = { width: 64, height: 32 };

it('compiles and frees modules that know nothing of it, also after one freed itself', async () => {
  const { root, log } = recordingRoot({ features: ['timestamp-query'] });
  const page = scope(root);
  const level = scope(page);
  const { hdr } = targets.create(level, size, { hdr: targets.HDR });
  bloom.create(level, { source: hdr });
  const early = bloom.create(level, { source: hdr });
  profiler.create(level);
  void hdr.output;
  const progress: number[] = [];
  await page.compile({ onProgress: (fraction) => progress.push(fraction) });
  expect(log.blocking).toBe(0);
  expect(log.pipelines).toBe(6);
  expect(progress.at(-1)).toBe(1);

  early.destroy();
  level.destroy();
  expect(log.alive()).toEqual([]);
  expect(() => level.createBuffer(d.u32)).toThrow('scope was destroyed');

  page.createBuffer(d.u32).$usage('storage');
  expect(log.alive()).toEqual([]);
  page.destroy();
});

it('compiles what drawings build for a pass, and leaves a plain root alone', async () => {
  const { root, log } = recordingRoot();
  const page = scope(root);
  const { hdr } = targets.create(page, size, { hdr: targets.HDR });
  const canvas = passes.create(page, { color: hdr });
  canvas.add(
    passes.drawing({
      ...passes.fullScreen,
      pixelOf: ({ uv }) => {
        'use gpu';
        return d.vec4f(uv, 0, 1);
      },
    }),
  );
  await page.compile();
  expect(log.pipelines).toBe(1);
  canvas.record(page.createCommandEncoder());
  expect(log.blocking).toBe(0);
  page.destroy();
  expect(log.alive()).toEqual([]);

  const glow = bloom.create(root, { source: hdr });
  await glow.initAsync();
  expect(log.blocking).toBe(0);
});

it('rejects a pending read when it ends', async () => {
  const { root } = recordingRoot();
  const page = scope(root);
  const read = readback.create(page, page.createBuffer(d.u32).$usage('storage')).next();
  page.destroy();
  await expect(read).rejects.toThrow('destroyed');
});

it('frees the last first, what it was given late at once, and the rest when one throws', () => {
  const { root } = recordingRoot();
  const freed: string[] = [];
  const page = scope(root);
  const part = scope(page);
  part.add(() => freed.push('part'));
  page.add({ destroy: () => freed.push('listener') });
  page.add(() => {
    throw new Error('stuck');
  });
  const leave = join(page, { destroy: () => freed.push('gone') });
  leave();
  expect(() => page.destroy()).toThrow('stuck');
  expect(freed).toEqual(['listener', 'part']);
  expect(part.destroyed).toBe(true);
  page.destroy();

  const late = { destroy: () => freed.push('late') };
  expect(page.add(late)).toBe(late);
  expect(freed).toEqual(['listener', 'part', 'late']);
});

it('stands in for its root in pipelines, uniforms and encoders', async () => {
  const { root } = recordingRoot();
  const page = scope(root);
  const amount = page.createUniform(d.f32, 2);
  const out = page.createMutable(d.f32);
  const kernel = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    out.$ = amount.$;
  });
  const pipeline = page.createComputePipeline({ compute: kernel });
  await page.compile();
  const encoder = page.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.dispatchWorkgroups(1);
  pass.end();
  encoder.submit();
  expect(page.device).toBe(root.device);
  expect(page.unwrap(pipeline)).toBe(root.unwrap(pipeline));
});

it('waits for what another call is compiling, and for what is made meanwhile', async () => {
  const { root } = recordingRoot();
  const page = scope(root);
  const amount = page.createMutable(d.f32);
  const kernel = () =>
    page.createGuardedComputePipeline(() => {
      'use gpu';
      amount.$ += 1;
    });
  const compiled: string[] = [];
  const slow = (name: string) => {
    const pipeline = kernel();
    const { initAsync } = pipeline;
    pipeline.initAsync = async () => {
      await initAsync.call(pipeline);
      await new Promise((resolve) => setTimeout(resolve, 5));
      compiled.push(name);
      return undefined as never;
    };
  };
  slow('first');
  const first = page.compile();
  slow('second');
  await page.compile();
  expect(compiled).toContain('first');
  expect(compiled).toContain('second');
  await first;
});

it('compiles a scope inside it within the same limit', async () => {
  const { root } = recordingRoot();
  const page = scope(root);
  const running = { now: 0, most: 0 };
  const leaf: pipelines.Warmable = {
    async initAsync() {
      running.most = Math.max(running.most, ++running.now);
      await Promise.resolve();
      running.now--;
    },
  };
  const limits: unknown[] = [];
  join(scope(page), {
    async initAsync(compile = pipelines.compile) {
      await Promise.resolve();
      limits.push(compile === pipelines.compile);
      await compile([leaf, leaf]);
    },
  });
  await page.compile({ maxInFlight: 1 });
  expect(limits).toEqual([false]);
});

it('uploads its tables before each submit of its loop, but manual ones only at flush', () => {
  const { root, bytes } = recordingRoot();
  const page = scope(root);
  const Lamp = table.define('Lamp', { host: { power: d.f32 } });
  const lamps = table.create(scope(page), Lamp, { capacity: 1 });
  const held = table.create(page, Lamp, { capacity: 1, upload: 'manual' });
  const powerIn = (of: typeof lamps) => new Float32Array(bytes(of.buffers.host!).buffer)[0];
  const loop = frames.create(page, (frame) => {
    void frame.encoder;
    lamps.add({ power: 2 });
    held.add({ power: 3 });
  });

  loop.run(0);
  expect([powerIn(lamps), powerIn(held)]).toEqual([2, 0]);
  held.flush();
  expect(powerIn(held)).toBe(3);
  page.destroy();
});
