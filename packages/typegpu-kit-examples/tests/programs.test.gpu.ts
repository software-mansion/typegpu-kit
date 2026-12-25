import { frames } from '@typegpu/kit';
import { offscreenSurface } from '@typegpu/kit/testing';
import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { expect, it } from 'vitest';
import type { createScene } from '../programs/grade-and-screenshot.ts';
import { programs } from './utils/programs.ts';

const SIZE = { width: 64, height: 36, format: 'bgra8unorm' } as const;

it.each(Object.entries(programs))('runs the frames of %s on a real device', async (_, make) => {
  const root = await gpuRoot();
  const surface = offscreenSurface(root, SIZE);
  const scene = await make(root, surface);
  const loop = frames.create(root, (frame) => scene.frame(frame));
  for (let i = 0; i < 4; i++) loop.run(i / 30);
  await root.device.queue.onSubmittedWorkDone();
  scene.destroy();
  root.destroy();
});

it('takes a screenshot', async () => {
  const root = await gpuRoot();
  const make = programs['grade-and-screenshot'] as typeof createScene;
  const scene = await make(root, offscreenSurface(root, SIZE));
  const shot = scene.screenshot();
  frames.create(root, (frame) => scene.frame(frame)).run(0);
  const { width, height, pixels } = await shot;
  expect({ width, height }).toEqual({ width: 64, height: 36 });
  expect(
    pixels.some((value, i) => i % 4 !== 3 && value > 128),
    'the torus shows',
  ).toBe(true);
  scene.destroy();
  root.destroy();
});
