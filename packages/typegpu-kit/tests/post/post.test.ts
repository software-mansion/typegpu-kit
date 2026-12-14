import { recordingRoot } from '@typegpu/kit/testing';
import { d, tgpu } from 'typegpu';
import { expect, it, vi } from 'vitest';
import * as bindings from '../../src/bindings.ts';
import * as pipelines from '../../src/pipelines.ts';
import * as targets from '../../src/targets.ts';
import * as bloom from '../../src/post/bloom.ts';
import * as finish from '../../src/post/finish.ts';
import * as post from '../../src/post/post.ts';

const format = 'rgba8unorm';
function setup() {
  const recording = recordingRoot();
  const { root } = recording;
  const screen = targets.create(
    root,
    { width: 64, height: 32 },
    {
      hdr: { format: 'rgba16float', sampled: true },
      out: { format },
    },
  );
  screen.fit();
  return { root, screen, recording };
}

it('fits active sizes and gives an override priority without reading the handle region', () => {
  const { screen } = setup();
  const source = post.sourceOf({
    source: {
      output: screen.hdr.output,
      get region(): never {
        throw Error();
      },
    },
    region: { width: 1, height: 100 },
  });
  const size = [0, 0];
  expect(post.fitRegion(size, source.output, source.region)).toBe(true);
  expect(size).toEqual([1, 32]);
  expect(post.fitRegion(size, source.output, source.region)).toBe(false);
  expect(post.fitRegion(size, source.output, undefined)).toBe(true);
  expect(size).toEqual([64, 32]);
});

it('reads each picture once in order and forwards compilation to the caller', async () => {
  const { root, screen } = setup();
  const reads: string[] = [];
  const picture = (name: string) => ({
    get output() {
      reads.push(name);
      return screen.hdr.output;
    },
    get region() {
      reads.push(name + ' region');
      return screen.hdr.region;
    },
  });
  const source = picture('source');
  const glow = picture('glow');
  const effects = [
    post.create(root, { format, source, fragment: post.sample }),
    post.fxaa(root, { format, source }),
    finish.create(root, { format, source, glow: null }),
    finish.create(root, { format, source, glow: source }),
    finish.create(root, { format, source, glow }),
  ];
  const eye = finish.exposure(root, { source });
  const compile = vi.fn<pipelines.Compile>((items) => pipelines.compile(items, { maxInFlight: 1 }));
  for (const effect of [...effects, eye]) await effect.initAsync(compile);
  expect(compile).toHaveBeenCalledTimes(6);
  expect(reads).toEqual([]);
  const encoder = root.createCommandEncoder();
  for (const effect of effects) effect.record(encoder, screen.out.view);
  eye.record(encoder);
  expect(reads).toEqual([
    'source',
    'source region',
    'source',
    'source region',
    'source',
    'source region',
    'source',
    'source region',
    'source',
    'source region',
    'glow',
    'glow region',
    'source',
    'source region',
  ]);
  eye.destroy();
});

it('emits only the displaced tap and shares a uniform', async () => {
  const { root, screen, recording } = setup();
  const offset = bindings
    .layout({ step: { uniform: d.vec2f } })
    .bind({ step: root.createUniform(d.vec2f, [1, 0]) });
  const warp = post.create(root, {
    source: screen.hdr,
    format,
    shared: [offset],
    fragment: (uv) => {
      'use gpu';
      return post.sample(uv + post.texel() * offset.$.step);
    },
  });
  await warp.initAsync();
  const shader = recording.log.shaders.find((code) => code.includes('@fragment'))!;
  expect(shader.match(/textureSampleLevel\(/g)).toHaveLength(1);
  warp.record(root.createCommandEncoder(), screen.out.view);
});

it('names the missing fill and rejects texture thunks and unsampled targets', () => {
  const { root, screen } = setup();
  for (const fn of [post.sample, post.texel])
    expect(() => tgpu.resolve([fn])).toThrow(/post.create/);
  expect(() =>
    // @ts-expect-error -- pass a picture handle
    post.create(root, { source: () => screen.hdr.output, format, fragment: post.sample }),
  ).toThrow(/handle/);
  // @ts-expect-error -- the output lacks sampled usage
  post.create(root, { source: screen.out, format, fragment: post.sample });
});

it('labels each pipeline for the debug breakdown', async () => {
  const { root, screen } = setup();
  const labels: (string | undefined)[] = [];
  const device = root.device;
  for (const key of ['createRenderPipelineAsync', 'createComputePipelineAsync'] as const) {
    const create = device[key].bind(device) as (descriptor: GPUPipelineDescriptorBase) => unknown;
    Object.assign(device, {
      [key]: (descriptor: GPUPipelineDescriptorBase) => {
        labels.push(descriptor.label);
        return create(descriptor);
      },
    });
  }
  const source = screen.hdr;
  const made = [
    post.create(root, { format, source, fragment: post.sample, label: 'warp' }),
    finish.exposure(root, { source }),
    post.fxaa(root, { format, source }),
    finish.create(root, { format, source }),
  ];
  await Promise.all(made.map((each) => each.initAsync()));
  expect(labels).toEqual(['warp', 'exposure', 'fxaa', 'finish']);
});

it('draws directly into a target handle, chains sampled outputs and respects dynamic regions', async () => {
  const recording = recordingRoot();
  const { root } = recording;
  let scale = 1;
  const screen = targets.create(
    root,
    { width: 64, height: 32 },
    {
      hdr: { format: 'rgba16float', sampled: true },
      mid: { format: 'rgba16float', sampled: true },
      plain: { format: 'rgba8unorm' },
    },
    { resolution: () => scale },
  );
  // Creating before fit() must not touch target.output or target.view eagerly
  const graded = post.create(root, {
    source: screen.hdr,
    target: screen.mid,
    fragment: post.sample,
  });
  const final = finish.create(root, { format, source: graded });
  const toPlain = post.create(root, {
    source: screen.hdr,
    target: screen.plain,
    fragment: post.sample,
  });

  screen.fit();
  await Promise.all([graded.initAsync(), final.initAsync(), toPlain.initAsync()]);
  expect(graded.output).toBe(screen.mid.output);
  expect(graded.region).toBe(screen.mid.region);

  // @ts-expect-error -- TargetEffect over a non-sampled target is not Rendered
  finish.create(root, { format, source: toPlain });

  const encoder = root.createCommandEncoder();
  graded.record(encoder);
  final.record(encoder, screen.plain.view);
  toPlain.record(encoder);
  encoder.submit();

  // Dynamic resolution shrinks active region without reallocating: record sets viewport
  scale = 0.5;
  screen.fit();
  const resized = root.createCommandEncoder();
  graded.record(resized);
  resized.submit();
  expect(graded.region.width).toBe(32);
  expect(graded.region.height).toBe(16);
});

it('rejects transient targets in post.create, synthesizes region when absent, and validates bloom levels', () => {
  const { root, screen } = setup();
  const ms = targets.create(
    root,
    { width: 64, height: 32 },
    { tmp: { format: 'rgba16float', transient: true } },
  );
  expect(() =>
    post.create(root, { source: screen.hdr, target: ms.tmp, fragment: post.sample }),
  ).toThrow(/transient/);

  const regionless: post.Destination & post.Rendered = {
    format: 'rgba16float',
    get output() {
      return screen.hdr.output;
    },
    get view() {
      return screen.hdr.view;
    },
    get levels() {
      return screen.hdr.levels;
    },
    get layers() {
      return screen.hdr.layers;
    },
    transient: false,
  };
  const effect = post.create(root, {
    source: screen.hdr,
    target: regionless,
    fragment: post.sample,
  });
  expect([effect.region.width, effect.region.height]).toEqual([64, 32]);

  for (const bad of [0, -1, 1.5, Number.NaN]) {
    expect(() => bloom.create(root, { source: screen.hdr, levels: bad })).toThrow(RangeError);
  }
});
