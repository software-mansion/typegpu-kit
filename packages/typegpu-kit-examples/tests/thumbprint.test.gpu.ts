import { frames, scope } from '@typegpu/kit';
import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { d } from 'typegpu';
import { expect, it } from 'vitest';
import { CELLS, GRID } from '../src/thumbprint/grid.ts';
import { createPrint } from '../src/thumbprint/print.ts';
import { createWater } from '../src/thumbprint/water.ts';

/** World z of a cell. */
const along = (index: number) => (Math.floor(index / GRID.x) + 0.5 - GRID.z / 2) / CELLS;

it('carries a flood through a dug channel, and keeps every drop of it', async () => {
  const root = scope(await gpuRoot());
  const print = createPrint(root);
  const water = createWater(root, print);
  await root.compile();

  const measure = async () => {
    const cells = await water.cells.read();
    const sum = (upper: boolean) =>
      cells.reduce((all, { y }, i) => (upper && along(i) > 1 ? all : all + y), 0);
    return {
      all: sum(false),
      upper: sum(true),
      least: cells.reduce((least, { y }) => Math.min(least, y), 0),
    };
  };
  const still = {
    gate: 0,
    open: 0,
    drain: 0,
    plug: 0,
    stroke: d.vec4f(0, 3.6, 0, 0.6),
    dig: 0.3,
    breach: d.vec4f(),
    gap: 0,
    seed: 3,
    laid: 100,
    fill: 0,
    touch: d.vec2f(),
  };
  const loop = frames.create(root, ({ encoder, index }) => {
    const pass = encoder.beginComputePass();
    if (index === 0) {
      print.choose('whorl', 3, () => 0.5, 0, 0);
      print.spread(100, 0.8);
      print.grow(pass, 60);
      water.flow.write(still);
      water.lay(pass);
      water.dig(pass);
    } else {
      water.step(pass, 100);
    }
    pass.end();
  });

  // Dry land but for a lake at the wrist, at the open end of the channel
  loop.run(0);
  const laid = await water.cells.read();
  water.cells.write(laid.map(({ x }, i) => d.vec2f(x, x < 0 && along(i) > 3 ? -x : 0)));
  const before = await measure();
  for (let i = 1; i <= 6; i++) loop.run(i / 60);
  const after = await measure();

  expect(before.upper).toBe(0);
  expect(after.upper).toBeGreaterThan(before.all * 0.05);
  expect(Math.abs(after.all / before.all - 1)).toBeLessThan(1e-3);
  expect(after.least).toBeGreaterThanOrEqual(0);
  loop.destroy();
  root.destroy();
});
