import * as bindings from '../../src/bindings.ts';
import * as cameras from '../../src/cameras.ts';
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
  it('traces and denoises in two passes of two pipelines, writing nothing in a steady frame', async () => {
    const { recording, occlusion, frame } = setup({ region: { width: 31.5, height: 15.2 } });
    await occlusion.initAsync();
    expect(recording.log.pipelines).toBe(2);
    for (const wgsl of recording.log.shaders) expect(wgsl).not.toContain('var<storage');

    frame();
    expect([occlusion.region.width, occlusion.region.height]).toEqual([32, 16]);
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

  it('clears to full visibility once when off, then records nothing', () => {
    const { recording, switched, frame } = setup({ temporal: true });
    frame();
    switched.on = false;
    const off = recorded(recording.log, () => {
      frame();
      frame();
    });
    expect(off).toEqual(['begin-render', 'end-render', 'submit', 'submit']);

    switched.on = true;
    const on = recorded(recording.log, frame);
    expect(on.filter((event) => event === 'draw')).toHaveLength(2);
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
    const occlusion = ao.from(root, {
      region,
      shared: [early.depth],
      depthAt: (uv) => {
        'use gpu';
        const p = d.vec2i(uv * d.vec2f(32, 16));
        return std.textureLoad(early.depth.$, p, 0);
      },
      toEye: (z) => {
        'use gpu';
        return z < 1 ? 1 / (1 - z * 0.99) : 0;
      },
      viewPosition: (uv, z) => {
        'use gpu';
        const dist = 1 / (1 - z * 0.99);
        return d.vec3f((uv * d.vec2f(2, -2) + d.vec2f(-1, 1)) * dist, dist);
      },
      radiusPixels: (dist, _uv, reach) => {
        'use gpu';
        return (reach * 16) / dist;
      },
    });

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
    run();
    expect(log.counts()).toEqual(counts);
    expect(log.writes.length).toBe(writes);
    occlusion.destroy();
  });
});
