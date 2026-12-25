// Runs an example of the old kit (lab/old) or this one on Dawn, with seeded randomness.
import type { TgpuRoot } from 'typegpu';
import { offscreenSurface } from '@typegpu/kit/testing';
import { fromDisk } from '../tests/utils/examples.ts';

export type Which = 'before' | 'after';

const hosts = {
  before: () => import('./old/packages/typegpu-kit-examples/src/hosts.ts'),
  after: () => import('../src/hosts.ts'),
};
const kits = {
  before: () => import('./old/packages/typegpu-kit/src/frames.ts'),
  after: () => import('../../typegpu-kit/src/frames.ts'),
};

const mulberry = (seed: number) => () => {
  seed = (seed + 0x6d2b79f5) | 0;
  let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};

const wait = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

/** Starts an example and returns what runs its next frame, `1 / 60` s on. */
export async function play(
  root: TgpuRoot,
  which: Which,
  name: string,
  size: { width: number; height: number },
  options: object = {},
) {
  const random = mulberry(Number(process.env.SEED ?? 1234));
  Math.random = random;
  const { create } = await hosts[which]();
  const frames = await kits[which]();
  const surface = offscreenSurface(root, { ...size, format: 'rgba8unorm' });
  const scene = await create(name, root, surface, fromDisk, options);
  const loop = frames.create(root, scene.frame as never);
  let frame = 0;
  const next = () => {
    Math.random = random;
    loop.run(frame++ / 60);
  };
  const state = { ready: scene.ready === undefined };
  const readiness = scene.ready?.then(() => (state.ready = true));
  await Promise.race([readiness, wait(4000)]);
  while (!state.ready) {
    next();
    await Promise.race([readiness, wait(10)]);
  }
  return {
    surface,
    next,
    frame: () => frame,
    destroy() {
      loop.destroy();
      scene.destroy?.();
    },
  };
}
