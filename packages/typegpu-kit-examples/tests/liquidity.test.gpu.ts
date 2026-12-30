import { expect, it } from 'vitest';
import { gpuRoot } from '@typegpu/kit/testing/dawn';
import type { Ground } from '../src/liquidity/ground.ts';
import { Stage, type StageView, WIDTH } from '../src/liquidity/stage.ts';
import { createWater } from '../src/liquidity/water.ts';

const COLUMNS = 128;
const ROWS = 64;
const CELL = WIDTH / COLUMNS;

/** The water over valleys and a pit, behind glass that reaches up to `support`. */
async function pool(support: number) {
  const root = await gpuRoot();
  const texture = () =>
    root.createTexture({ size: [COLUMNS, ROWS], format: 'r32float' }).$usage('storage', 'sampled');
  const heights = texture();
  root.device.queue.writeTexture(
    { texture: root.unwrap(heights) },
    Float32Array.from({ length: COLUMNS * ROWS }, (_, i) => {
      const x = (i % COLUMNS) / COLUMNS;
      const z = Math.floor(i / COLUMNS) / ROWS;
      return 1 + Math.cos(x * 12) * 0.6 + z * z * 2 + (Math.floor(x * 40) % 2) * 0.3;
    }),
    { bytesPerRow: COLUMNS * 4 },
    [COLUMNS, ROWS],
  );
  const uniform = root.createUniform(Stage);
  uniform.patch({ support });
  const ground = { columns: COLUMNS, rows: ROWS, heights, old: heights } as unknown as Ground;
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
  const { water, run, depths } = await pool(1.6);
  water.pour([{ x: 1, z: 1, radius: 1, rate: 40 }]);
  run(120);
  const full = volume(await depths());
  water.pour([]);
  run(120 * 10);
  const kept = await depths();
  expect(volume(kept)).toBeLessThan(full);
  expect(volume(kept)).toBeGreaterThan(1);
});
