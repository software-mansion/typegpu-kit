import * as bindings from '../../src/bindings.ts';
import * as cameras from '../../src/cameras.ts';
import * as frames from '../../src/frames.ts';
import * as passes from '../../src/passes.ts';
import * as pipelines from '../../src/pipelines.ts';
import * as targets from '../../src/targets.ts';
import type * as profiler from '../../src/profiler.ts';
import { recordingRoot, type RecordingRoot } from '@typegpu/kit/testing';
import { d, tgpu } from 'typegpu';
import { describe, expect, it } from 'vitest';
import * as ao from '../../src/render/ao.ts';
import * as lighting from '../../src/render/lighting.ts';
import * as materials from '../../src/render/materials.ts';
import * as shading from '../../src/render/shading.ts';
import { recorded } from '../recorded.ts';

const cameraUniformCount = (wgsl: string) =>
  wgsl.match(/var<uniform>\s+\w+:\s*Camera\b/g)?.length ?? 0;

function setup(options: { normal?: boolean; region?: targets.SizeSource } = {}) {
  const recording = recordingRoot();
  const { root } = recording;
  const size = { width: 64, height: 32 };
  const early = targets.create(root, size, {
    normal: { format: 'rg16float', scale: 0.5, sampled: true },
    depth: { format: 'depth32float', scale: 0.5, sampled: true },
  });
  const view = cameras.orbit(root, { size, target: [0, 0, 0], distance: 6 });
  const switched = { on: true };
  const occlusion = ao.create(root, {
    camera: view,
    depth: early.depth,
    enabled: () => switched.on,
    ...(options.normal && { normal: early.normal }),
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

/** The last state written: the region, the frame and whether the last picture counts. */
const stateOf = ({ log, bytes }: RecordingRoot) => {
  const written = bytes(log.writes.at(-1)!.buffer).slice().buffer;
  const [width, height] = new Float32Array(written);
  const [, , , settled] = new Uint32Array(written);
  return { width, height, settled };
};
const PASSES = ['begin-render', 'draw', 'end-render', 'begin-render', 'draw', 'end-render'];

/** A white wall that fills the screen, shaded with all the kit's light. */
const lit = (label: string, blend?: GPUBlendState) =>
  passes.drawing({
    ...passes.fullScreen,
    label,
    ...(blend && { blend }),
    pixelOf: () => {
      'use gpu';
      const point = shading.pointAt(d.vec3f(), d.vec3f(0, 1, 0));
      return d.vec4f(shading.shade(materials.matte(d.vec3f(1)), point), 1);
    },
  });

describe('ao', () => {
  it('traces and denoises, blending with the last frame until it is stale', async () => {
    const region = { width: 31.5, height: 15.2 };
    const { recording, occlusion, frame } = setup({ region });
    await occlusion.initAsync();
    expect(recording.log.pipelines).toBe(2);
    for (const wgsl of recording.log.shaders) expect(wgsl).not.toContain('var<storage');
    // The denoise finds where a pixel was from the distance the trace wrote
    expect(recording.log.shaders.filter((wgsl) => wgsl.includes('texture_depth'))).toHaveLength(1);

    frame();
    expect(stateOf(recording)).toEqual({ width: 32, height: 16, settled: 0 });
    expect(occlusion.region).toMatchObject({ width: 32, height: 16 });
    frame();
    frame();
    const counts = recording.log.counts();
    const writes = recording.log.writes.length;
    expect(recorded(recording.log, frame)).toEqual([...PASSES, 'submit']);
    expect(recording.log.counts()).toEqual(counts);
    expect(recording.log.writes.length).toBe(writes + 1);
    expect(stateOf(recording).settled).toBe(1);

    for (const invalidate of [
      () => occlusion.reset(),
      () => ((region.width = 24), (region.height = 12)),
    ]) {
      invalidate();
      frame();
      expect(stateOf(recording).settled).toBe(0);
      frame();
      expect(stateOf(recording).settled).toBe(1);
    }

    occlusion.destroy();
    expect(
      recording.log.alive({ uniforms: false }).filter((item) => item.includes('rg16float')),
    ).toEqual([]);
  });

  it('builds on the last submitted frame past a discarded one, and starts over once disabled', () => {
    const { root, recording, occlusion, switched } = setup();
    const manual = frames.manual();
    let tick = 0;
    const step = (discard = false) => {
      const f = manual.begin(root.createCommandEncoder(), tick++ / 60);
      occlusion.record(f);
      const { settled } = stateOf(recording);
      if (!discard) f.encoder.submit();
      manual.settle(f, discard ? 'discarded' : 'submitted');
      return settled;
    };

    expect([step(true), step(), step()]).toEqual([0, 0, 1]);
    const { output } = occlusion;
    expect(step(true)).toBe(1);
    // The discarded frame drew over the other picture, so the last one that submitted stays
    expect(occlusion.output).toBe(output);
    expect([step(), step()]).toEqual([1, 1]);

    // Disabled clears once, again after a discarded clear, then records nothing
    switched.on = false;
    expect(
      recorded(recording.log, () => {
        step(true);
        step();
        step();
      }),
    ).toEqual(['begin-render', 'end-render', 'begin-render', 'end-render', 'submit', 'submit']);
    switched.on = true;
    expect([step(), step()]).toEqual([0, 1]);
  });

  it("dims shading's ambient light through its own camera when shared", () => {
    const { root } = recordingRoot();
    const size = { width: 32, height: 32 };
    const early = targets.create(root, size, {
      depth: { format: 'depth32float', sampled: true },
    });
    const prepassView = cameras.orbit(root, { size, target: [0, 0, 0], distance: 6 });
    const otherView = cameras.orbit(root, { size, target: [0, 0, 0], distance: 6 });
    const occlusion = ao.create(root, { camera: prepassView, depth: early.depth });
    const shared = bindings.share(root, [occlusion]);
    const written = root.createBuffer(d.f32).$usage('storage').as('mutable');

    const compileWith = (passView: cameras.View) => {
      const kernel = tgpu.computeFn({ workgroupSize: [1] })(() => {
        'use gpu';
        const eye = cameras.current.$.position;
        written.$ = shading.occlusion.$!(eye + d.vec3f(0, 0, -1));
      });
      return tgpu.resolve([
        root
          .pipe(passView.inject())
          .pipe(shared.inject())
          .createComputePipeline({ compute: kernel }),
      ]);
    };

    expect(cameraUniformCount(compileWith(prepassView))).toBe(1);
    expect(cameraUniformCount(compileWith(otherView))).toBe(2);
  });

  it('leaves out a drawing that fills no occlusion over the shared one', () => {
    const { root, log } = recordingRoot();
    const size = { width: 32, height: 32 };
    const early = targets.create(root, size, {
      color: { format: 'rgba16float' },
      depth: { format: 'depth32float', sampled: true },
    });
    const camera = cameras.orbit(root, { size, target: [0, 0, 0], distance: 6 });
    const occlusion = ao.create(root, { camera, depth: early.depth });
    const light = lighting.create(root);
    const scene = passes
      .create(root, { color: early.color, camera, shared: [occlusion] })
      .pipe(light.inject());
    const glass = lit('glass', pipelines.blend.over);
    scene.add(
      lit('stone'),
      glass.pipe((cfg) => cfg.with(shading.occlusion, null)),
    );
    scene.record(root.createCommandEncoder());

    const reads = (label: string) => log.shadersOf?.(label).join().includes('texture_2d<f32>');
    expect([reads('stone'), reads('glass')]).toEqual([true, false]);
  });
});
