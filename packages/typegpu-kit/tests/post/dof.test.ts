import * as bindings from '../../src/bindings.ts';
import * as cameras from '../../src/cameras.ts';
import * as finish from '../../src/post/finish.ts';
import * as targets from '../../src/targets.ts';
import { recordingRoot } from '@typegpu/kit/testing';
import { d, std, tgpu } from 'typegpu';
import { describe, expect, expectTypeOf, it } from 'vitest';
import * as dof from '../../src/post/dof.ts';
import { recorded } from '../recorded.ts';

function setup(options: { autofocus?: boolean; radius?: dof.Radius; rings?: 2 | 3 } = {}) {
  const recording = recordingRoot();
  const { root } = recording;
  const size = { width: 64, height: 32 };
  const screen = targets.create(root, size, {
    hdr: { format: 'rgba16float', sampled: true },
  });
  screen.fit();
  const early = targets.create(root, size, {
    depth: { format: 'depth32float', scale: 0.5, sampled: true },
  });
  early.fit();
  const view = cameras.orbit(root, { size, target: [0, 0, 0], distance: 6 });
  const before = recording.log.alive({ uniforms: false });
  const blur = dof.create(root, {
    camera: view,
    source: screen.hdr,
    depth: early.depth,
    ...options,
  });
  const frame = () => {
    const encoder = root.createCommandEncoder();
    blur.record(encoder);
    encoder.submit();
  };

  return { recording, root, size, screen, early, view, before, blur, frame };
}

const pass = ['begin-render', 'draw', 'end-render'];

/** The gather's WGSL with `rings`. */
const gatherWith = async (rings: 2 | 3) => {
  const { recording, blur } = setup({ rings });
  await blur.initAsync();
  return recording.log.shaders.find((wgsl) => wgsl.includes('fn gather'))!;
};

/** Tints the near field orange and the far field blue over the picture. */
const focusBand = (color: d.v3f, uv: d.v2f) => {
  'use gpu';
  const r = dof.circle(uv);
  const tint = std.select(d.vec3f(1, 0.45, 0.1), d.vec3f(0.1, 0.45, 1), r > 0);
  return std.mix(color, tint, std.saturate(std.abs(r) * 100));
};

/** Counts the gather's loads of the half-resolution picture. */
const loads = (wgsl: string) => wgsl.match(/textureLoad\(prepared,/g)?.length;

const distanceAt = (uv: d.v2f) => {
  'use gpu';
  return uv.y;
};
const customRadius = (distance: number) => {
  'use gpu';
  return distance * 0.01;
};

describe('dof', () => {
  it('prepares, tiles, reaches, gathers and composites in five passes, writing nothing in a steady frame', async () => {
    const { recording, blur, frame, before } = setup();
    await blur.initAsync();
    expect(recording.log.pipelines).toBe(5);
    const drawn = recording.log.shaders.filter((wgsl) => wgsl.includes('@fragment'));
    for (const wgsl of drawn) expect(wgsl).not.toContain('var<storage');

    frame();
    const counts = recording.log.counts();
    const writes = recording.log.writes.length;
    expect(recorded(recording.log, frame)).toEqual([
      ...pass,
      ...pass,
      ...pass,
      ...pass,
      ...pass,
      'submit',
    ]);
    expect(recording.log.counts()).toEqual(counts);
    expect(recording.log.writes.length).toBe(writes);

    expect(blur.aim).toBeUndefined();
    expect(recording.log.alive({ uniforms: false })).toHaveLength(before.length + 5);
    blur.destroy();
    expect(recording.log.alive({ uniforms: false })).toEqual(before);
  });

  it('only allocates a focus kernel when requested', async () => {
    const { recording, blur, frame } = setup({ autofocus: true });
    await blur.initAsync();
    expect(recording.log.pipelines).toBe(6);
    blur.aim!(0.5, 0.5);
    frame();
    const aimed = recording.log.writes.length;
    expect(recorded(recording.log, frame).slice(0, 5)).toEqual([
      'begin-compute',
      'dispatch',
      'end-compute',
      'copy-buffer',
      'begin-render',
    ]);
    expect(recording.log.writes.length).toBe(aimed + 1);
  });

  it('reads each ring four taps a quarter turn apart, without trigonometry', async () => {
    const three = await gatherWith(3);
    // The centre and four loads per ring, each in a loop of 2r steps
    expect(loads(three)).toBe(13);
    expect(loads(await gatherWith(2))).toBe(9);
    expect(three).not.toMatch(/\b(cos|sin)\(/);
  });

  it('calls the radius it is given, which reads the focus under a point', async () => {
    const recording = recordingRoot();
    const { root } = recording;
    const cursor = root.createUniform(d.vec2f, d.vec2f(0.5));
    const underCursor = (distance: number, _uv: d.v2f) => {
      'use gpu';
      return dof.thinLens(distance, dof.distanceAt(cursor.$));
    };
    const size = { width: 64, height: 32 };
    const screen = targets.create(root, size, { hdr: { format: 'rgba16float', sampled: true } });
    const early = targets.create(root, size, {
      depth: { format: 'depth32float', sampled: true },
    });
    screen.fit();
    early.fit();
    const view = cameras.orbit(root, { size, target: [0, 0, 0], distance: 6 });
    const blur = dof.create(root, {
      camera: view,
      source: screen.hdr,
      depth: early.depth,
      radius: underCursor,
    });
    await blur.initAsync();
    const reading = recording.log.shaders.filter((wgsl) => wgsl.includes('fn underCursor'));
    // The prepare and the composite
    expect(reading).toHaveLength(2);
  });

  it('refuses lens and distanceAt outside the radius', () => {
    const { root, view } = setup();
    const kernel = tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      dof.thinLens(2, 3);
    });
    expect(() =>
      root.pipe(view.inject()).createComputePipeline({ compute: kernel }).initSync(),
    ).toThrow('Call `dof.thinLens`, `dof.distanceAt` and `dof.focus` only from the `radius`');
  });

  it('shows the circle through a shared part that follows a resize, keeping the pipelines', () => {
    const { recording, root, size, screen, early, blur, frame } = setup();
    const shared = bindings.share(root, [blur]);
    const focusView = finish.create(root, {
      format: 'bgra8unorm',
      source: blur,
      shared,
      grade: tgpu.fn(focusBand).pipe(blur.inject()),
    });
    const output = root.createTexture({ size: [64, 32], format: 'bgra8unorm' }).$usage('render');
    const record = () => {
      const encoder = root.createCommandEncoder();
      blur.record(encoder);
      const shown = encoder.beginRenderPass({
        colorAttachments: [
          { view: output.createView('render'), loadOp: 'clear', storeOp: 'store' },
        ],
      });

      focusView.draw(shown);
      shown.end();
      encoder.submit();
    };
    record();
    const wgsl = recording.log.shaders.find((code) => code.includes('fn focusBand'))!;
    expect(wgsl.match(/var part0_prepared: texture_2d<f32>/g)).toHaveLength(1);

    const pipelines = recording.log.pipelines;
    const textures = recording.log.textures;
    size.width = 128;
    screen.fit();
    early.fit();
    record();
    // The source and the depth, then the five of the depth of field
    expect(recording.log.textures - textures).toBe(2 + 5);
    expect(recording.log.pipelines).toBe(pipelines);
    frame();
  });

  it('shares only textures with the finish pass and skips the full-size output', async () => {
    const { root, recording, screen, early, view } = setup();
    const before = recording.log.textures;
    const lens = dof.gather(root, { source: screen.hdr, camera: view, depth: early.depth });
    expect(recording.log.textures - before).toBe(0);
    expect(Object.keys(lens.part.entries)).toEqual(['prepared', 'blurred', 'depth']);
    const finishPass = finish.create(root, {
      source: screen.hdr,
      glow: screen.hdr,
      format: 'bgra8unorm',
      shared: [lens],
      beforeTone: lens.composite,
    });
    const pipelines = recording.log.pipelines;
    await lens.initAsync();
    expect(recording.log.pipelines - pipelines).toBe(4);
    await finishPass.initAsync();
    const final = recording.log.shaders.find((code) => code.includes('part0_blurred'))!;
    expect(new Set(final.match(/@group\(\d+\)/g)).size).toBe(4);
    expect(final.match(/: texture_(?:depth_)?2d/g)).toHaveLength(5);
    expect(final.match(/: sampler;/g)).toHaveLength(2);
    expect(final.match(/var<uniform>/g)?.length).toBeLessThanOrEqual(12);
    const encoder = root.createCommandEncoder();
    expect(recorded(recording.log, () => lens.record(encoder))).toEqual([
      ...pass,
      ...pass,
      ...pass,
      ...pass,
    ]);
    expect(recording.log.textures - before).toBe(4);
    finishPass.record(
      encoder,
      root
        .unwrap(root.createTexture({ size: [64, 32], format: 'bgra8unorm' }).$usage('render'))
        .createView(),
    );
    encoder.submit();
  });

  it('accepts only a complete camera or custom lens for either factory', () => {
    const { root, screen, view, early } = setup();
    const source = screen.hdr;
    for (const make of [dof.create, dof.gather]) {
      const lens = make(root, { source, distanceAt, radius: customRadius });
      expect(Object.keys(lens.part.entries)).toEqual(['prepared', 'blurred']);
      expect(lens.aim).toBeUndefined();
      lens.destroy();
      type Input = Parameters<typeof make>[1];
      expectTypeOf({ source, camera: view }).not.toExtend<Input>();
      expectTypeOf({ source, distanceAt }).not.toExtend<Input>();
      expectTypeOf({
        source,
        distanceAt,
        radius: customRadius,
        camera: view,
        depth: early.depth,
      }).not.toExtend<Input>();
      expectTypeOf({
        source,
        distanceAt,
        radius: customRadius,
        autofocus: true,
      }).not.toExtend<Input>();
    }
  });

  it('refuses rings other than 2 or 3', () => {
    expect(() => setup({ rings: 4 as 3 })).toThrow('Depth of field takes 2 or 3 rings, got 4.');
  });
});
