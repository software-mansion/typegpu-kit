import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { d } from 'typegpu';
import { expect, it } from 'vitest';
import { createRain } from '../src/mood-lake/rain.ts';
import { Face, FACES } from '../src/mood-lake/relief.ts';
import { CORNER, createWater } from '../src/mood-lake/water.ts';

/**
 * How much water each second leaves on the face and in all, from a full smile, below the eyes,
 * which make their own.
 */
async function pour(moods: readonly number[], spill: number) {
  const root = await gpuRoot();
  const faces = root.createUniform(d.arrayOf(Face, FACES));
  const show = (mood: number, open: number) => {
    const face = {
      place: d.vec2f(),
      size: 1,
      mood,
      look: d.vec2f(),
      shut: 0,
      frown: 0,
      tears: d.vec2f(),
      lift: 0,
      spill: open,
    };
    faces.write([face, face, face]);
  };
  const water = createWater(root, faces, 576);
  const rain = createRain(root, faces, water);
  const record = (steps: (pass: Parameters<typeof water.step>[0]) => void) => {
    const encoder = root.createCommandEncoder();
    const pass = encoder.beginComputePass();
    steps(pass);
    pass.end();
    encoder.submit();
  };
  const held = async () => {
    const [depths, ground] = await Promise.all([water.water.read(), water.ground.read()]);
    let island = 0;
    let all = 0;
    let least = 0;
    const below = Math.ceil((0.1 - CORNER.y) / water.cell);
    for (let i = below * water.cells; i < water.cells ** 2; i++) {
      least = Math.min(least, depths[i]!);
      all += depths[i]!;
      if (ground[i]! > 0) island += depths[i]!;
    }
    expect(least).toBe(0);
    return { island, all };
  };

  show(1, 0);
  rain.fill.write({ eyes: d.vec4f(), mouths: d.vec4f(0.385, 0, 0, 0) });
  water.prepare([0], 0, 0);
  record((pass) => {
    rain.flood(pass);
    water.still(pass);
  });
  const seconds = [await held()];
  for (const mood of moods) {
    show(mood, spill);
    water.prepare([0], 0, 60);
    record((pass) => {
      for (let i = 0; i < 60; i++) water.step(pass);
    });
    seconds.push(await held());
  }
  root.destroy();
  return seconds;
}

it('keeps the lake in a held smile', async () => {
  const [full, , , after] = await pour([1, 1, 1], 0);
  expect(full!.all).toBeGreaterThan(0);
  // Films at its shore dry, and nothing is made
  expect(after!.all / full!.all).toBeGreaterThan(0.95);
  expect(after!.all / full!.all).toBeLessThan(1.0001);
  expect(after!.island / after!.all).toBeGreaterThan(0.99);
});

it('pours the lake off the island when the lip drops', async () => {
  const [full, , after] = await pour([-1, -1], 1);
  expect(after!.island / full!.island).toBeLessThan(0.3);
  expect(after!.all).toBeLessThan(full!.all);
  expect(after!.all).toBeGreaterThan(after!.island);
});
