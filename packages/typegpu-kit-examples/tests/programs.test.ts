import { readdirSync } from 'node:fs';
import { frames, scope } from '@typegpu/kit';
import { offscreenSurface, recordingRoot } from '@typegpu/kit/testing';
import { expect, it } from 'vitest';
import { settle } from './utils/examples.ts';
import { programs } from './utils/programs.ts';

it('runs every program the package ships', () => {
  const files = readdirSync(new URL('../programs/', import.meta.url));
  expect(files.map((file) => file.replace('.ts', '')).toSorted()).toEqual(
    Object.keys(programs).toSorted(),
  );
});

it.each(Object.entries(programs))(
  '%s records steady frames and frees all it made',
  async (_, make) => {
    const { root, log } = recordingRoot();
    const surface = offscreenSurface(root, { width: 64, height: 36, format: 'bgra8unorm' });
    const its = scope(root);
    const scene = await make(its, surface);
    const loop = frames.create(root, (frame) => scene.frame(frame));
    const run = async (from: number, to: number) => {
      for (let i = from; i < to; i++) {
        loop.run(i / 30);
        await settle();
      }
    };

    const { blocking } = log;
    await run(0, 6);
    expect(log.blocking - blocking, 'pipelines a frame waited for').toBe(0);
    const counts = log.counts();
    await run(6, 10);
    expect(log.counts()).toEqual(counts);

    loop.destroy();
    its.destroy();
    expect(log.alive()).toEqual(['[Texture "offscreen surface"]']);
  },
);
