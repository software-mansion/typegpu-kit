import { frames, scope } from '@typegpu/kit';
import { offscreenSurface } from '@typegpu/kit/testing';
import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { expect, it } from 'vitest';
import type { createScene } from '../programs/grade-and-screenshot.ts';
import { programs } from './utils/programs.ts';

it('takes a screenshot', async () => {
  const root = await gpuRoot();
  const make = programs['grade-and-screenshot'] as typeof createScene;
  const its = scope(root);
  const scene = await make(
    its,
    offscreenSurface(root, { width: 64, height: 36, format: 'bgra8unorm' }),
  );
  const shot = scene.screenshot();
  frames.create(root, (frame) => scene.frame(frame)).run(0);
  const { width, height, pixels } = await shot;
  expect({ width, height }).toEqual({ width: 64, height: 36 });
  expect(
    pixels.some((value, i) => i % 4 !== 3 && value > 128),
    'the torus shows',
  ).toBe(true);
  its.destroy();
  root.destroy();
});
