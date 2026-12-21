import * as bindings from '../../src/bindings.ts';
import * as cameras from '../../src/cameras.ts';
import * as frames from '../../src/frames.ts';
import * as targets from '../../src/targets.ts';
import type * as profiler from '../../src/profiler.ts';
import { recordingRoot } from '@typegpu/kit/testing';
import { d, std, tgpu } from 'typegpu';
import { describe, expect, it } from 'vitest';
import * as ao from '../../src/render/ao.ts';
import { recorded } from '../recorded.ts';

const cameraUniformCount = (wgsl: string) =>
  wgsl.match(/var<uniform>\s+\w+:\s*Camera\b/g)?.length ?? 0;

function setup(
  options: { temporal?: boolean; normal?: boolean; region?: targets.SizeSource } = {},
) {
  const recording = recordingRoot();
  const { root } = recording;
  const size = { width: 64, height: 32 };
  const early = targets.create(root, size, {
    normal: { format: 'rg16float', scale: 0.5, sampled: true },
    depth: { format: 'depth32float', scale: 0.5, sampled: true },
  });
  early.fit();
  const view = cameras.orbit(root, { size, target: [0, 0, 0], distance: 6 });
  const switched = { on: true };
  const occlusion = ao.create(root, {
    camera: view,
    depth: early.depth,
    enabled: () => switched.on,
    ...(options.normal && { normal: early.normal }),
    ...(options.temporal !== undefined && { temporal: options.temporal }),
    ...(options.region && { region: options.region }),
  });
  const begun: (GPURenderPassDescriptor | GPUComputePassDescriptor | undefined)[] = [];
  const frame = (timing?: profiler.Timed) => {
    const encoder = root.createCommandEncoder();
    const raw = root.unwrap(encoder);
    const [render, compute] = [raw.beginRenderPass.bind(raw), raw.beginComputePass.bind(raw)];
    raw.beginRenderPass = (descriptor) => (begun.push({ ...descriptor }), render(descriptor));
    raw.beginComputePass = (descriptor) => (begun.push({ ...descriptor }), compute(descriptor));
    occlusion.record(encoder, timing);
    encoder.submit();
  };

  return { recording, root, size, early, view, occlusion, switched, begun, frame };
}

describe('ao', () => {
  it('traces, denoises and keeps temporal history by default, writing nothing in a steady frame', async () => {
    const region = { width: 31.5, height: 15.2 };
    const { recording, occlusion, frame } = setup({ region });
    await occlusion.initAsync();
    expect(recording.log.pipelines).toBe(2);
    for (const wgsl of recording.log.shaders) expect(wgsl).not.toContain('var<storage');

    // Frame 1 seeds history (valid = 0); frame 2 enables blending (valid = 1); frame 3+ is steady
    frame();
    expect([occlusion.region.width, occlusion.region.height]).toEqual([32, 16]);
    frame();
    const counts = recording.log.counts();
    const writes = recording.log.writes.length;
    expect(recorded(recording.log, frame)).toEqual([
      'begin-render',
      'draw',
      'end-render',
      'begin-render',
      'draw',
      'end-render',
      'copy-texture',
      'copy-buffer',
      'submit',
    ]);
    expect(recording.log.counts()).toEqual(counts);
    expect(recording.log.writes.length).toBe(writes);

    // reset() and region changes each invalidate history for one frame, then return to zero writes
    for (const invalidate of [
      () => occlusion.reset(),
      () => ((region.width = 24), (region.height = 12)),
    ]) {
      const before = recording.log.writes.length;
      invalidate();
      frame();
      expect(recording.log.writes.length).toBe(before + 1);
      frame();
      expect(recording.log.writes.length).toBe(before + 2);
      frame();
      expect(recording.log.writes.length).toBe(before + 2);
    }

    occlusion.destroy();
    expect(
      recording.log.alive({ uniforms: false }).filter((item) => item.includes('rg16float')),
    ).toEqual([]);
  });

  it('skips history and copies when temporal is false, writing nothing in a steady frame', async () => {
    const { recording, occlusion, frame } = setup({ temporal: false });
    await occlusion.initAsync();
    expect(recording.log.pipelines).toBe(2);
    for (const wgsl of recording.log.shaders) expect(wgsl).not.toContain('var<storage');

    frame();
    const counts = recording.log.counts();
    const writes = recording.log.writes.length;
    expect(recorded(recording.log, frame)).toEqual([
      'begin-render',
      'draw',
      'end-render',
      'begin-render',
      'draw',
      'end-render',
      'submit',
    ]);
    expect(recording.log.counts()).toEqual(counts);
    expect(recording.log.writes.length).toBe(writes);
  });

  it('invalidates history on discarded frames and when disabled then re-enabled', () => {
    const { root, recording, occlusion, switched } = setup();
    const manual = frames.manual();
    let tick = 0;
    const step = (discard = false) => {
      const f = manual.begin(root.createCommandEncoder(), tick++ / 60);
      occlusion.record(f);
      if (!discard) f.encoder.submit();
      manual.settle(f, discard ? 'discarded' : 'submitted');
    };

    // Discarded first frame keeps history unseeded (valid stays 0, then flips to 1)
    step(true);
    let w = recording.log.writes.length;
    step();
    expect(recording.log.writes.length).toBe(w);
    step();
    expect(recording.log.writes.length).toBe(w + 1);

    // Discarded frame after seeding invalidates history (valid 1 -> 0 -> 1)
    w = recording.log.writes.length;
    step(true);
    step();
    expect(recording.log.writes.length).toBe(w + 1);
    step();
    expect(recording.log.writes.length).toBe(w + 2);

    // Discarded frame after reset() keeps history fresh on the next submitted frame
    occlusion.reset();
    step(true);
    w = recording.log.writes.length;
    step();
    expect(recording.log.writes.length).toBe(w);
    step();
    expect(recording.log.writes.length).toBe(w + 1);

    // Disabled clears once, then records nothing; re-enabling reseeds history (valid 0 -> 1)
    switched.on = false;
    expect(
      recorded(recording.log, () => {
        step();
        step();
      }),
    ).toEqual(['begin-render', 'end-render', 'submit', 'submit']);
    switched.on = true;
    w = recording.log.writes.length;
    expect(recorded(recording.log, step).filter((event) => event === 'draw')).toHaveLength(2);
    expect(recording.log.writes.length).toBe(w + 1);
    step();
    expect(recording.log.writes.length).toBe(w + 2);
    step();
    expect(recording.log.writes.length).toBe(w + 2);
  });

  it('deduplicates camera uniforms when ao.at matches the pass camera and binds both when distinct', () => {
    const { root } = recordingRoot();
    const size = { width: 32, height: 32 };
    const early = targets.create(root, size, {
      depth: { format: 'depth32float', sampled: true },
    });
    early.fit();
    const prepassView = cameras.orbit(root, { size, target: [0, 0, 0], distance: 6 });
    const otherView = cameras.orbit(root, { size, target: [0, 0, 0], distance: 6 });
    const occlusion = ao.create(root, { camera: prepassView, depth: early.depth });
    const shared = bindings.share(root, [occlusion]);
    const out = root.createBuffer(d.f32).$usage('storage');
    const written = out.as('mutable');

    const compileWith = (passView: cameras.View) => {
      const kernel = tgpu.computeFn({ workgroupSize: [1] })(() => {
        'use gpu';
        const eye = cameras.current.$.position;
        written.$ = ao.at(eye + d.vec3f(0, 0, -1));
      });
      return tgpu.resolve([
        root
          .pipe(passView.inject())
          .pipe(shared.inject())
          .createComputePipeline({ compute: kernel }),
      ]);
    };

    const sameWgsl = compileWith(prepassView);
    const otherWgsl = compileWith(otherView);

    expect(cameraUniformCount(sameWgsl)).toBe(1);
    expect(cameraUniformCount(otherWgsl)).toBe(2);
  });

  it('resolves ao.from without camera uniforms and writes nothing in a steady frame', async () => {
    const { root, log } = recordingRoot();
    const region = { width: 32, height: 16 };
    const early = targets.create(root, region, {
      depth: { format: 'depth32float', sampled: true },
    });
    early.fit();
    const fromOptions = {
      region,
      shared: [early.depth],
      temporal: true,
      depthAt: (uv: d.v2f) => {
        'use gpu';
        const p = d.vec2i(uv * d.vec2f(32, 16));
        return std.textureLoad(early.depth.$, p, 0);
      },
      toEye: (z: number) => {
        'use gpu';
        return z < 1 ? 1 / (1 - z * 0.99) : 0;
      },
      viewPosition: (uv: d.v2f, z: number) => {
        'use gpu';
        const dist = 1 / (1 - z * 0.99);
        return d.vec3f((uv * d.vec2f(2, -2) + d.vec2f(-1, 1)) * dist, dist);
      },
      radiusPixels: (dist: number, _uv: d.v2f, reach: number) => {
        'use gpu';
        return (reach * 16) / dist;
      },
    };
    // Even if an options object carries `temporal: true` structurally, `ao.from` stays spatial
    const occlusion = ao.from(root, fromOptions);

    await occlusion.initAsync();
    expect(log.pipelines).toBe(2);
    for (const wgsl of log.shaders) {
      expect(wgsl).not.toContain('var<storage');
      expect(cameraUniformCount(wgsl)).toBe(0);
    }

    const run = () => {
      const encoder = root.createCommandEncoder();
      occlusion.record(encoder);
      encoder.submit();
    };
    run();
    const counts = log.counts();
    const writes = log.writes.length;
    expect(recorded(log, run)).toEqual([
      'begin-render',
      'draw',
      'end-render',
      'begin-render',
      'draw',
      'end-render',
      'submit',
    ]);
    expect(log.counts()).toEqual(counts);
    expect(log.writes.length).toBe(writes);
    occlusion.destroy();
  });
});
