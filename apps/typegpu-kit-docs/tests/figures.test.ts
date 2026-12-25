import { frames, scope } from '@typegpu/kit';
import type { CreateScene, Scene } from '@typegpu/kit/hosting';
import { offscreenSurface, recordingRoot } from '@typegpu/kit/testing';
import { describe, expect, it } from 'vitest';
import type { Loading } from 'typegpu-kit-examples/contract';
import { fromDisk } from 'typegpu-kit-examples/testing';

/**
 * Every figure's scene, by its file; each must run with no options, or with what its `load` reads,
 * as an example's `assets.ts` does.
 */
const scenes = import.meta.glob<{
  createScene: CreateScene<object | undefined, Scene>;
  load?: (loading: Loading) => Promise<object>;
}>('../src/components/viz/*.scene.ts', { eager: true });

/** Every figure's program, by its file; each must run with no options. */
const programs = import.meta.glob<{ createProgram: () => unknown }>(
  '../src/components/viz/*.program.ts',
  { eager: true },
);

describe.each(Object.entries(scenes))('%s', (_path, { createScene, load }) => {
  it('submits a frame at a time and creates nothing in a steady one', async () => {
    const options = await load?.(fromDisk);
    const { root, log } = recordingRoot({ features: ['indirect-first-instance'] });
    const surface = offscreenSurface(root, { width: 64, height: 40, format: 'bgra8unorm' });
    const its = scope(root);
    const scene = await createScene(its, surface, options);
    const loop = frames.create(root, scene.frame);
    log.events.length = 0;

    loop.run(0);
    loop.run(1 / 60);
    const steady = log.counts();
    loop.run(2 / 60);
    expect(log.counts()).toEqual(steady);
    expect(log.events.filter((event) => event === 'submit')).toHaveLength(3);

    loop.destroy();
    scene.destroy?.();
    its.destroy();
    expect(log.alive({ uniforms: false })).toEqual(['[Texture "offscreen surface"]']);
  });
});

it.each(Object.entries(programs))('runs %s with no options', async (_path, { createProgram }) => {
  const program = (await createProgram()) as { destroy?: () => void } | undefined;
  program?.destroy?.();
});
