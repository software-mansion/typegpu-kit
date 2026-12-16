import { recordingRoot } from '@typegpu/kit/testing';
import { expect, it, vi } from 'vitest';
import * as pipelines from '../../src/pipelines.ts';
import * as targets from '../../src/targets.ts';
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
