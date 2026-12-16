import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { d } from 'typegpu';
import { expect, it } from 'vitest';
import { createJumpFlood, NONE } from '../src/jump-flood/jump-flood.ts';
import { createMap } from '../src/jump-flood/map.ts';

const SIZE = 64;

/** Floods a grid once, and reads back each cell's seed and each seed's position. */
async function flooded(immediates: boolean, switchTo = immediates) {
  const root = await gpuRoot();
  const flood = createJumpFlood(root, {
    size: SIZE,
    seeds: 12,
    format: 'bgra8unorm',
    time: root.createUniform(d.f32),
    target: { width: 16, height: 9 },
    paint: createMap(root, { size: SIZE, seeds: 12 }).paint,
    immediates,
  });
  await flood.setImmediates(switchTo);

  const encoder = root.createCommandEncoder();
  const pass = encoder.beginComputePass();
  flood.flood(pass);
  pass.end();
  encoder.submit();

  const [cells, seeds] = await Promise.all([flood.cells.read(), flood.seeds.read()]);
  root.destroy();

  const count = cells.length / 2;
  const half = flood.passes % 2;
  return {
    cells: cells.slice(half * count, (half + 1) * count),
    positions: seeds.map(({ position }) => position),
  };
}

it('finds the nearest seed of almost every cell, with immediates or with bind groups', async () => {
  const withImmediates = await flooded(true);
  expect((await flooded(false)).cells).toEqual(withImmediates.cells);
  expect((await flooded(false, true)).cells).toEqual(withImmediates.cells);

  const { cells, positions } = withImmediates;
  const distance = (seed: number, x: number, y: number) =>
    Math.hypot(positions[seed].x * SIZE - x - 0.5, positions[seed].y * SIZE - y - 0.5);

  let wrong = 0;
  for (let y = 0; y < SIZE; y++) {
    for (let x = 0; x < SIZE; x++) {
      const found = cells[y * SIZE + x];
      expect(found).not.toBe(NONE);
      const nearest = Math.min(...positions.map((_, seed) => distance(seed, x, y)));
      if (distance(found, x, y) > nearest + 1e-4) wrong++;
    }
  }
  // Jump flooding is approximate; the extra pass of step 1 mends most of what it misses.
  expect(wrong / (SIZE * SIZE)).toBeLessThan(0.01);
});
