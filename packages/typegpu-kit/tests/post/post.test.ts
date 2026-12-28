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

it('reads pictures as it draws, not before, and forwards compilation to the caller', async () => {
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
  expect(new Set(reads)).toEqual(new Set(['source', 'source region', 'glow', 'glow region']));
  eye.destroy();
});

it('draws into the region of a target, or over a whole view', () => {
  const { root, log } = recordingRoot();
  const screen = targets.create(
    root,
    { width: 64, height: 32 },
    { hdr: { format: 'rgba16float', sampled: true }, soft: { format: 'rgba16float' } },
    { resolution: 0.5 },
  );
  screen.fit();
  const viewports: number[][] = [];
  const encoder = root.createCommandEncoder();
  const begin = encoder.beginRenderPass.bind(encoder);
  encoder.beginRenderPass = (descriptor) => {
    const pass = begin(descriptor);
    pass.setViewport = (...size) => void viewports.push(size);
    return pass;
  };
  const soften = post.create(root, {
    source: screen.hdr,
    format: 'rgba16float',
    fragment: post.sample,
  });
  const final = finish.create(root, { source: screen.hdr, format: 'rgba16float' });
  soften.record(encoder, screen.soft);
  soften.record(encoder, screen.soft.view);
  final.record(encoder, screen.soft);
  encoder.submit();
  expect(viewports).toEqual([
    [0, 0, 32, 16, 0, 1],
    [0, 0, 32, 16, 0, 1],
  ]);
  expect(log.events.filter((event) => event === 'draw')).toHaveLength(3);
});

it('chains pictures, handing back the source while off, and creates nothing in a steady frame', () => {
  const { root, screen, recording } = setup();
  let on = true;
  const fragment = post.sample;
  const first = post.picture(root, { source: screen.hdr, fragment, enabled: () => on });
  const second = post.picture(root, { source: first, fragment });
  const frame = () => {
    const encoder = root.createCommandEncoder();
    for (const effect of [first, second]) effect.record(encoder);
    encoder.submit();
  };
  frame();
  expect(first.output).not.toBe(screen.hdr.output);
  expect(second.output).not.toBe(first.output);
  const { textures, bindGroups, pipelines: made } = recording.log;
  frame();
  expect(recording.log).toMatchObject({ textures, bindGroups, pipelines: made });

  on = false;
  recording.log.events.length = 0;
  frame();
  expect(first.output).toBe(screen.hdr.output);
  expect(recording.log.events.filter((event) => event === 'draw')).toHaveLength(1);
});
