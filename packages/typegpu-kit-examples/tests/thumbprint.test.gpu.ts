import { frames, scope } from '@typegpu/kit';
import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { d } from 'typegpu';
import { expect, it } from 'vitest';
import { createPrint } from '../src/thumbprint/print.ts';
import { createWater } from '../src/thumbprint/water.ts';

it('keeps every drop of the flood while no gate is open', async () => {
  const root = scope(await gpuRoot());
  const print = createPrint(root);
  const water = createWater(root, print);
  await root.compile();

  const volume = async () => {
    const depths = (await water.cells.read()).map(({ y }) => y);
    return { sum: depths.reduce((sum, depth) => sum + depth, 0), depths };
  };
  const closed = {
    gate: 0,
    open: 0,
    drain: 0,
    plug: 0,
    stroke: d.vec4f(),
    dig: 0,
    breach: d.vec4f(),
    gap: 0,
    seed: 3,
    laid: 100,
    fill: 1,
    touch: d.vec2f(),
  };
  const loop = frames.create(root, ({ encoder, index }) => {
    const pass = encoder.beginComputePass();
    if (index === 0) {
      print.choose('whorl', 3, () => 0.5, 0, 0);
      print.spread(100, 0.8);
      print.grow(pass, 60);
      water.flow.write(closed);
      water.lay(pass);
    } else {
      water.step(pass, 100);
    }
    pass.end();
  });

  loop.run(0);
  const before = await volume();
  // A lake let go down a freshly dug channel is the roughest ride the water gets
  for (let i = 1; i <= 6; i++) loop.run(i / 60);
  const after = await volume();

  expect(before.sum).toBeGreaterThan(100);
  expect(Math.abs(after.sum / before.sum - 1)).toBeLessThan(1e-3);
  expect(after.depths.every((depth) => depth >= 0)).toBe(true);
  expect(after.depths).not.toEqual(before.depths);
  loop.destroy();
  root.destroy();
});
