import { expect, it } from 'vitest';
import { gpuRoot } from '@typegpu/kit/testing/dawn';
import type { Ground } from '../src/liquidity/ground.ts';
import { Stage, type StageView, WIDTH } from '../src/liquidity/stage.ts';
import { createWater } from '../src/liquidity/water.ts';

const COLUMNS = 128;
const ROWS = 64;
const CELL = WIDTH / COLUMNS;

/** Heights of valleys, with walls between them like candles, `slid` cells along. */
const relief = (slid = 0) =>
  Float32Array.from({ length: COLUMNS * ROWS }, (_, i) => {
    const x = (i % COLUMNS) / COLUMNS;
    const z = Math.floor(i / COLUMNS) / ROWS;
    const wall = Math.floor(((i % COLUMNS) + slid) / 4) % 2;
    return 1 + Math.cos(x * 12) * 0.6 + z * z * 2 + (z < 0.1 ? wall * 0.6 : 0);
  });

/** The water over valleys and a pit, behind glass that reaches up to `support`. */
async function pool(support: number) {
  const root = await gpuRoot();
  const texture = () =>
    root.createTexture({ size: [COLUMNS, ROWS], format: 'r32float' }).$usage('storage', 'sampled');
  const heights = texture();
  const old = texture();
  const raise = (target: typeof heights, slid = 0) =>
    root.device.queue.writeTexture(
      { texture: root.unwrap(target) },
      relief(slid),
      { bytesPerRow: COLUMNS * 4 },
      [COLUMNS, ROWS],
    );
  raise(heights);
  const uniform = root.createUniform(Stage);
  uniform.patch({ support });
  const ground = { columns: COLUMNS, rows: ROWS, heights, old } as unknown as Ground;
  const water = createWater(root, { uniform } as unknown as StageView, ground);
  return {
    water,
    run(steps: number) {
      const encoder = root.createCommandEncoder();
      const pass = encoder.beginComputePass();
      for (let i = 0; i < steps; i++) water.step(pass);
      pass.end();
      encoder.submit();
    },
    /** Slides the walls by a cell, as the market moves on, and takes `steps` steps. */
    slide(by: number, steps = 2) {
      raise(old, by - 1);
      raise(heights, by);
      const encoder = root.createCommandEncoder();
      const pass = encoder.beginComputePass();
      water.carry(pass);
      for (let i = 0; i < steps; i++) water.step(pass);
      pass.end();
      encoder.submit();
    },
    /** Depths by cell. */
    async depths() {
      const { device } = root;
      const bytes = COLUMNS * 4;
      const buffer = device.createBuffer({
        size: bytes * ROWS,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      const encoder = device.createCommandEncoder();
      encoder.copyTextureToBuffer(
        { texture: root.unwrap(water.depth) },
        { buffer, bytesPerRow: bytes },
        [COLUMNS, ROWS],
      );
      device.queue.submit([encoder.finish()]);
      await buffer.mapAsync(GPUMapMode.READ);
      const depths = new Float32Array(buffer.getMappedRange().slice(0));
      buffer.destroy();
      return depths;
    },
  };
}

const volume = (depths: Float32Array) => depths.reduce((sum, deep) => sum + deep, 0) * CELL * CELL;

it('keeps every drop behind the glass, through a violent pour', async () => {
  const { water, run, depths } = await pool(20);
  water.pour([{ x: 1, z: 3, radius: 0.8, rate: 40 }]);
  run(120);
  const poured = await depths();
  expect(poured.every((deep) => deep >= 0 && deep < 20)).toBe(true);
  water.pour([]);
  const before = volume(poured);
  expect(before).toBeGreaterThan(20);
  run(600);
  expect(volume(await depths()) / before).toBeCloseTo(1, 3);
});

it('comes to rest at one level', async () => {
  const { water, run, depths } = await pool(20);
  water.pour([{ x: 1, z: 3, radius: 1, rate: 60 }]);
  run(180);
  water.pour([]);
  run(120 * 25);
  const now = await depths();
  run(1);
  const next = await depths();
  const most = now.reduce((worst, deep, i) => Math.max(worst, Math.abs(deep - next[i]!)), 0);
  expect(most).toBeLessThan(0.004);
});

it('lets out over the glass only what stands above the support line', async () => {
  const support = 1.6;
  const { water, run, depths } = await pool(support);
  water.pour([{ x: 1, z: 1, radius: 1, rate: 40 }]);
  run(120);
  const full = volume(await depths());
  water.pour([]);
  run(120 * 12);
  const kept = await depths();
  expect(volume(kept)).toBeLessThan(full);
  // The valley at the glass stands just over the line
  const floor = 1 - 0.6;
  const deepest = Math.max(...kept.slice(0, COLUMNS));
  expect(deepest).toBeGreaterThan(support - floor - 0.05);
  expect(deepest).toBeLessThan(support - floor + 0.05);
});

it('stays level as the candles slide through it, and hardly gains or loses any', async () => {
  const { water, run, slide, depths } = await pool(20);
  water.pour([{ x: 1, z: 1, radius: 1, rate: 60 }]);
  run(240);
  water.pour([]);
  run(120 * 10);
  const before = volume(await depths());

  slide(1, 0);
  const ground = relief(1);
  const moved = await depths();
  const levels = Array.from(moved.slice(0, COLUMNS)).flatMap((deep, i) =>
    deep > 0.05 ? [deep + ground[i]!] : [],
  );
  // Where the water does not go with the walls, they leave steps of over 1 in it
  expect(levels.length).toBeGreaterThan(COLUMNS / 4);
  expect(Math.max(...levels) - Math.min(...levels)).toBeLessThan(0.1);

  for (let i = 2; i <= 40; i++) slide(i);
  const after = await depths();
  expect(Math.abs(volume(after) / before - 1)).toBeLessThan(0.02);
  expect(Math.max(...after)).toBeLessThan(6);
});
