import * as cameras from '../../src/cameras.ts';
import * as targets from '../../src/targets.ts';
import type * as profiler from '../../src/profiler.ts';
import { recordingRoot } from '@typegpu/kit/testing';
import { describe, expect, it } from 'vitest';
import * as ao from '../../src/render/ao.ts';
import { recorded } from '../recorded.ts';

function setup(options: { temporal?: boolean; normal?: boolean } = {}) {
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
    ...(options.temporal && { temporal: true }),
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
    const { recording, occlusion, frame } = setup();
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
});
