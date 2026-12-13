import type { SampledFlag, TgpuTexture } from 'typegpu';
import { expect, it, vi } from 'vitest';
import { recordingRoot } from '../src/testing.ts';
import * as mipmaps from '../src/mipmaps.ts';
import * as targets from '../src/targets.ts';
import * as frames from '../src/frames.ts';
import { recorded } from './recorded.ts';

const passes = {
  storage: ['begin-compute', 'dispatch', 'dispatch', 'end-compute'],
  render: Array.from({ length: 4 }, () => ['begin-render', 'draw', 'end-render']).flat(),
};

it('records nothing for a single level with no source', () => {
  const { root, log } = recordingRoot();
  const texture = root
    .createTexture({ size: [8, 8], format: 'rgba16float' })
    .$usage('sampled', 'storage');
  const levels = mipmaps.create(root, { output: texture }, { combine: mipmaps.mean });
  const encoder = root.createCommandEncoder();

  levels.record(encoder);
  encoder.submit();

  expect(log.events).toEqual(['submit']);
});

it.each(['storage', 'render'] as const)(
  'records a dispatch per level, or a pass per level and layer, through %s usage',
  (usage) => {
    const { root, log } = recordingRoot();
    const texture = root
      .createTexture({ size: [8, 8, 2], format: 'rgba16float', mipLevelCount: 3 })
      .$usage('sampled', usage);
    const levels = mipmaps.create(root, { output: texture }, { combine: mipmaps.mean });
    const record = () => {
      const encoder = root.createCommandEncoder();
      levels.record(encoder);
      encoder.submit();
    };
    record();
    const counts = log.counts();

    expect(recorded(log, record)).toEqual([...passes[usage], 'submit']);
    expect(log.counts()).toEqual(counts);
  },
);

it('names the property that keeps a texture or source out of a fill route', () => {
  const { root } = recordingRoot();
  // Props the types reject still reach `create` through a texture typed `any`
  const texture = (props: object): TgpuTexture & SampledFlag =>
    root
      .createTexture({ size: [8, 8], format: 'rgba16float', mipLevelCount: 2, ...props })
      .$usage('sampled', 'storage');
  const combine = mipmaps.mean;
  const destination = { output: texture({}) };
  const levels = mipmaps.create(root, destination, { combine });
  const encoder = root.createCommandEncoder();
  levels.record(encoder);
  const record = (props: object, options: mipmaps.Options = { combine }) =>
    mipmaps.create(root, { output: texture(props) }, options).record(encoder);

  expect(() => record({ format: 'r32uint' })).toThrow(
    "requires a format with float texels, not 'r32uint'",
  );
  expect(() => record({ dimension: '3d' })).toThrow("requires dimension '2d', not '3d'");
  expect(() => record({}, { combine, source: { output: texture({ dimension: '3d' }) } })).toThrow(
    "A mipmaps source requires dimension '2d', not '3d'",
  );
  expect(() => record({}, { combine, source: { output: texture({ size: [8, 8, 2] }) } })).toThrow(
    'The mipmaps source has 2 array layers. It must match the destination texture, which has 1.',
  );
  destination.output = texture({ format: 'rgba8unorm' });
  expect(() => levels.record(encoder)).toThrow(
    "format 'rgba16float' and must be created with 'storage' usage",
  );
  const conservative = {
    coverage: 'conservative',
    source: { output: texture({ size: [17, 8] }) },
  } as const;
  expect(() => record({}, { combine, ...conservative })).toThrow(
    '`mipmaps.mean` would weigh twice',
  );
  const farthest = { combine: mipmaps.largest, ...conservative };
  expect(() => record({}, farthest)).not.toThrow();
  expect(() => record({ size: [7, 4] }, farthest)).toThrow('at least 8×4');
});

it('requires handles and exposes no of method', () => {
  const { root } = recordingRoot();
  const texture = root
    .createTexture({ size: [4, 4], format: 'rgba8unorm' })
    .$usage('sampled', 'render');
  const combine = mipmaps.mean;
  // @ts-expect-error A function is not a handle.
  expect(() => mipmaps.create(root, () => texture, { combine })).toThrow('output getter');
  // @ts-expect-error Fixed textures also need a handle.
  expect(() => mipmaps.create(root, texture, { combine })).toThrow('output: texture');
  expect(() =>
    // @ts-expect-error The source also takes a handle.
    mipmaps.create(root, { output: texture }, { combine, source: () => texture }),
  ).toThrow('output getter');
  expect(mipmaps.create(root, { output: texture }, { combine })).not.toHaveProperty('of');
});

it('follows flat targets and reuses both sides of a pair after each fit', async () => {
  const { root, log } = recordingRoot();
  const size = { width: 8, height: 8 };
  const spec = { ...targets.HDR, mips: 3 } as const;
  const screen = targets.create(root, size, { hdr: spec, other: spec });
  const pair = targets.pair(screen.hdr, screen.other);
  const fixed = mipmaps.create(root, screen.hdr, { combine: mipmaps.mean });
  const levels = mipmaps.create(root, pair.write, { combine: mipmaps.mean });
  const loop = frames.create(root, (frame) => {
    fixed.record(frame);
    levels.record(frame);
    pair.swap();
  });
  screen.fit();
  const compile = vi.fn(async () => {});
  await levels.initAsync(compile);
  expect(compile).toHaveBeenCalledWith([
    expect.objectContaining({ initAsync: expect.any(Function) }),
  ]);
  for (const width of [8, 16]) {
    size.width = width;
    screen.fit();
    loop.run(width);
    const first = log.counts();
    loop.run(width + 1);
    expect(log.counts()).not.toEqual(first);
    const counts = log.counts();
    loop.run(width + 2);
    loop.run(width + 3);
    expect(log.counts()).toEqual(counts);
  }
  loop.destroy();
  screen.destroy();
});
