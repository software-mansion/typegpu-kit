import * as bindings from '../../src/bindings.ts';
import * as cameras from '../../src/cameras.ts';
import * as frames from '../../src/frames.ts';
import * as passes from '../../src/passes.ts';
import * as targets from '../../src/targets.ts';
import type * as profiler from '../../src/profiler.ts';
import { recordingRoot } from '@typegpu/kit/testing';
import { d, tgpu } from 'typegpu';
import { describe, expect, it, vi } from 'vitest';
import * as lighting from '../../src/render/lighting.ts';
import * as ao from '../../src/render/ao.ts';
import * as shading from '../../src/render/shading.ts';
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

const Vertex = d.struct({ position: d.vec4f, normal: d.vec3f });
const corner = () => {
  'use gpu';
  return Vertex({ position: d.vec4f(0, 0, 0.5, 1), normal: d.vec3f(0, 1, 0) });
};
const pixelOf = () => {
  'use gpu';
  return Vertex();
};

const sky = (material: shading.Material, point: shading.Point) => {
  'use gpu';
  return shading.hemisphere(material, point) * ao.at(point.position);
};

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

  it('copies the next frame in with temporal, and reads the normal it is given', async () => {
    const { recording, occlusion, frame } = setup({ temporal: true, normal: true });
    await occlusion.initAsync();
    frame();
    expect(recording.log.events.slice(-2)).toEqual(['copy-buffer', 'submit']);
    const trace = recording.log.shaders.find((wgsl) => wgsl.includes('texture_depth_2d'))!;
    expect(trace.match(/texture_2d<f32>/g)).toHaveLength(1);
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

  it('times both passes while on, and an empty pass while off, as the shadows do', () => {
    const { root, switched, begun, frame } = setup();
    const querySet = root.device.createQuerySet({ type: 'timestamp', count: 2 });
    const timestampWrites = { querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 };
    frame({ timestampWrites });
    switched.on = false;
    frame({ timestampWrites });
    frame({ timestampWrites });
    expect(begun.map((descriptor) => descriptor?.timestampWrites)).toEqual([
      { querySet, beginningOfPassWriteIndex: 0 },
      { querySet, endOfPassWriteIndex: 1 },
      undefined,
      timestampWrites,
      timestampWrites,
    ]);
  });

  it('clears again when off after a discarded frame, and after the depth changes size', () => {
    const { recording, root, size, early, switched, occlusion, frame } = setup();
    switched.on = false;
    const lost = frames.create(root, (each) => {
      occlusion.record(each);
      throw new Error('lost');
    });
    expect(() => lost.run(0)).toThrow('lost');
    const off = frames.create(root, (each) => occlusion.record(each));
    expect(recorded(recording.log, () => (off.run(0), off.run(1)))).toEqual([
      'begin-render',
      'end-render',
      'submit',
    ]);
    size.width = 80;
    early.fit();
    expect(recorded(recording.log, frame)).toEqual(['begin-render', 'end-render', 'submit']);
  });

  it('follows the depth to a new size once, keeping the pipelines that share its part', () => {
    const { recording, root, size, early, view, occlusion, frame } = setup();
    const shared = bindings.share(root, [occlusion]);
    const light = lighting.create(root, {
      shading: { ambient: tgpu.fn(sky).pipe(occlusion.inject()) },
    });
    const screen = targets.create(root, size, {
      hdr: { format: 'rgba16float', sampled: true },
      depth: { format: 'depth24plus' },
    });
    screen.fit();
    const scene = passes
      .create(root, { color: screen.hdr, depth: screen.depth, shared })
      .pipe(view.inject())
      .pipe(light.inject());
    const lit = passes.output(d.vec4f, {
      write: () => {
        'use gpu';
        const material = shading.Material({
          color: d.vec3f(1),
          roughness: 1,
          emission: d.vec3f(),
          metallic: 0,
          occlusion: 1,
        });
        return d.vec4f(shading.shade(material, shading.pointAt(d.vec3f(), d.vec3f(0, 1, 0))), 1);
      },
    });
    const drawn = scene.add({
      Vertex,
      at: corner,
      pixelOf,
      color: lit,
      draw: (pass) => pass.draw(3),
    });
    const record = () => {
      const encoder = root.createCommandEncoder();
      occlusion.record(encoder);
      scene.record(encoder, drawn);
      encoder.submit();
    };
    record();
    const wgsl = recording.log.shaders.find((code) => code.includes('part0_occlusion'))!;
    expect(Object.keys(occlusion.part.entries)).toEqual(['occlusion']);
    expect(wgsl.match(/var part0_occlusion: texture_2d<f32>/g)).toHaveLength(1);
    expect(wgsl).toMatch(/var<uniform> \w+: State/);

    const pipelines = recording.log.pipelines;
    const textures = recording.log.textures;
    const groups = recording.log.bindGroups;
    size.width = 128;
    early.fit();
    screen.fit();
    record();
    // The prepass's two and the scene's two, then the occlusion's two
    expect(recording.log.textures - textures).toBe(2 + 2 + 2);
    expect(recording.log.pipelines).toBe(pipelines);
    const made = recording.log.bindGroups - groups;
    record();
    frame();
    expect(recording.log.bindGroups - groups).toBe(made);
  });

  it('asks for its share as the first pipeline that reads it builds, before any resize', () => {
    const { root, view, occlusion } = setup();
    const kernel = tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      ao.at(d.vec3f());
    });
    expect(() =>
      root.pipe(view.inject()).createComputePipeline({ compute: kernel }).initSync(),
    ).toThrow('Share the occlusion (`shared: [occlusion]`) before reading `ao.at`.');
    const reading = root.pipe(view.inject()).pipe(occlusion.inject());
    expect(() => reading.createComputePipeline({ compute: kernel }).initSync()).toThrow(
      'Share the occlusion texture before creating pipelines that read `ao.at`.',
    );
    const shared = bindings.share(root, [occlusion]);
    expect(() =>
      root
        .pipe(view.inject())
        .pipe(shared.inject())
        .createComputePipeline({ compute: kernel })
        .initSync(),
    ).not.toThrow();
  });

  it('retries the same temporal sample after a manual discard', () => {
    const { root, occlusion } = setup({ temporal: true });
    const host = frames.manual();
    const offsets: number[] = [];
    for (const outcome of ['discarded', 'submitted', 'submitted'] as const) {
      const encoder = root.createCommandEncoder();
      const raw = root.unwrap(encoder);
      const copy = vi.spyOn(raw, 'copyBufferToBuffer');
      const frame = host.begin(encoder, 0);
      occlusion.record(frame);
      offsets.push(Number(copy.mock.calls[0][1]));
      if (outcome === 'submitted') encoder.submit();
      host.settle(frame, outcome);
    }
    expect(offsets).toEqual([4, 4, 8]);
  });

  it('reconstructs normals through custom readers without camera bindings', async () => {
    const { root, log } = recordingRoot();
    const region = { width: 12, height: 9 };
    const aoMap = ao.from(root, {
      region,
      depthAt: (uv) => {
        'use gpu';
        return uv.y;
      },
      viewPosition: (uv, z) => {
        'use gpu';
        return d.vec3f(uv, z);
      },
      toEye: (z) => {
        'use gpu';
        return z;
      },
      radiusPixels: (distance) => {
        'use gpu';
        return 4 / distance;
      },
    });
    await aoMap.initAsync();
    expect(log.shaders.join('')).not.toMatch(/texture_depth_2d|struct Camera/);
    const encoder = root.createCommandEncoder();
    aoMap.record(encoder);
    expect(log.events.filter((e) => e === 'draw')).toHaveLength(2);
    expect(aoMap.region).toEqual(region);
  });

  it('refuses slices outside 1 to 3 and invalid depth or normal inputs', () => {
    const { root, early, view } = setup();
    expect(() => ao.create(root, { camera: view, depth: early.depth, slices: 4 as 3 })).toThrow(
      'The occlusion takes 1 to 3 slices, got 4.',
    );
    const unsampled = targets.create(
      root,
      { width: 32, height: 32 },
      { depth: { format: 'depth24plus' }, normal: { format: 'rg16float' } },
    );
    // @ts-expect-error -- depth target lacks sampled: true
    ao.create(root, { camera: view, depth: unsampled.depth });
    // @ts-expect-error -- pass a depth handle instead of a function
    ao.create(root, { camera: view, depth: () => early.depth.output });
    // @ts-expect-error -- normal target lacks sampled: true
    ao.create(root, { camera: view, depth: early.depth, normal: unsampled.normal });
  });
});
