import { gltf } from '@typegpu/kit';
import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { expect, it } from 'vitest';
import { createCollapse, DECIDED } from '../src/wave-collapse/collapse.ts';
import { rulesOf, SIDES, type Rules } from '../src/wave-collapse/rules.ts';
import { MODELS, type TileName } from '../src/wave-collapse/tiles.ts';
import { readFromDisk } from './utils/examples.ts';

const { parts } = gltf.read(await readFromDisk('wave-collapse/models/tiles.glb'), {
  parts: MODELS,
});
const rules = rulesOf((name) => parts[name].meshes[0]);

const STEPS = [
  [0, -1],
  [1, 0],
  [0, 1],
  [-1, 0],
];

type Held = readonly (Rules['variants'][number] | undefined)[];

/** Pairs of neighbours whose shared edges differ, and cells that hold nothing. */
function faults(held: Held, size: number) {
  let found = 0;
  held.forEach((variant, i) => {
    if (!variant) found++;
    for (let side = 1; side < SIDES - 1; side++) {
      const x = (i % size) + STEPS[side][0];
      const y = Math.floor(i / size) + STEPS[side][1];
      if (x >= size || y >= size) continue;
      const beside = held[y * size + x];
      if (variant?.sockets[side] !== beside?.accepts[(side + 2) % SIDES]) found++;
    }
  });
  return found;
}

it('solves a map whose every edge matches, and heals what a stroke clears', async () => {
  const root = await gpuRoot();
  const wave = createCollapse(root, rules);
  const size = 64;
  wave.map.write({
    size,
    seed: 1,
    now: 0,
    reach: 1e6,
    origin: [0, 0],
    strokeFrom: [0, 0],
    strokeTo: [0, 0],
    strokeRadius: 0,
    town: 0,
    wet: 0,
    hills: 1,
  });

  const step = async (passes: number) => {
    const encoder = root.createCommandEncoder();
    const pass = encoder.beginComputePass();
    wave.step(pass, size, passes);
    pass.end();
    encoder.submit();
    const cells = (await wave.buffer.read()).slice(0, size * size);
    const open = cells.filter(({ entropy }) => entropy !== DECIDED).length;
    const held = cells.map(({ options }) => {
      const word = options.findIndex((bits) => bits !== 0);
      return word < 0 ? undefined : rules.variants[word * 32 + 31 - Math.clz32(options[word])];
    });
    return { open, held };
  };
  /** Steps until every cell is decided, then once more, and returns what each holds. */
  const solve = async () => {
    for (let passes = 0; passes < 3000; passes += 50) {
      const { open } = await step(50);
      if (process.env.WAVE_LOG) process.stdout.write(`${passes + 50} passes: ${open} open\n`);
      if (open === 0) return (await step(2)).held;
    }
    throw new Error('The map did not settle.');
  };

  const held = await solve();
  expect(faults(held, size)).toBe(0);
  expect(held.slice(0, size).every((variant) => variant?.tile === 'water')).toBe(true);
  if (process.env.WAVE_LOG) {
    const counts: Partial<Record<TileName, number>> = {};
    for (const variant of held) counts[variant!.tile] = (counts[variant!.tile] ?? 0) + 1;
    process.stdout.write(`${JSON.stringify(counts, null, 1)}\n`);
  }

  wave.map.patch({ strokeFrom: [20, 20], strokeTo: [44, 30], strokeRadius: 5 });
  expect((await step(1)).open).toBeGreaterThan(200);
  wave.map.patch({ strokeRadius: 0 });
  const healed = await solve();
  expect(faults(healed, size)).toBe(0);
  expect(healed.some((variant, i) => variant !== held[i])).toBe(true);

  wave.destroy();
  root.destroy();
});
