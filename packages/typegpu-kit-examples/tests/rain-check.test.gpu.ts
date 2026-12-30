import { frames, scope } from '@typegpu/kit';
import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { d, tgpu, type TgpuRoot } from 'typegpu';
import { afterEach, expect, it } from 'vitest';
import { indexOf, inPage, placeOf, TICK } from '../src/rain-check/cells.ts';
import { createWater } from '../src/rain-check/water.ts';
import { CELL, CELLS, PAGE } from '../src/rain-check/week.ts';

const COUNT = CELLS.x * CELLS.z;
const CALM = {
  at: d.vec2f(0, -0.6),
  radius: 1,
  rain: 0,
  finger: d.vec2f(99),
  push: d.vec2f(),
  pour: 0,
  open: 0,
  drying: 0,
  still: 0,
  seconds: 0,
};

let gpu: Awaited<ReturnType<typeof gpuRoot>> | undefined;
afterEach(() => {
  gpu?.destroy();
  gpu = undefined;
});

/** Water on an empty page, stepped tick by tick, and how much of it there is. */
function lake(device: TgpuRoot) {
  const root = scope(device);
  const water = createWater(
    root,
    () => {
      'use gpu';
      return d.vec3f(0, 0, 99);
    },
    () => {
      'use gpu';
      return d.i32(-1);
    },
  );
  const depths = root.createMutable(d.arrayOf(d.f32, COUNT));
  const measure = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [8, 8],
      in: { gid: d.builtin.globalInvocationId },
    })(({ gid }) => {
      'use gpu';
      const cell = d.vec2i(gid.xy);
      if (inPage(cell)) {
        depths.$[indexOf(cell)] = water.read(placeOf(cell)).depth;
      }
    }),
  });
  let steps = 0;
  let now = 0;
  const loop = frames.create(root, (frame) => {
    const pass = frame.encoder.beginComputePass();
    for (let i = 0; i < steps; i++) water.step(pass);
    pass.end();
  });
  return {
    run(ticks: number, weather: Partial<typeof CALM>) {
      water.weather.write({ ...CALM, ...weather });
      steps = ticks;
      loop.run((now += TICK));
    },
    async volume() {
      measure.dispatchWorkgroups(CELLS.x / 8, CELLS.z / 8);
      const each = await depths.read();
      expect(each.every((depth) => depth >= 0 && Number.isFinite(depth))).toBe(true);
      return each.reduce((sum, depth) => sum + depth, 0) * CELL * CELL;
    },
  };
}

it('keeps all its water while a finger drives it into the rim', async () => {
  gpu = await gpuRoot();
  const { run, volume } = lake(gpu);
  run(40, { rain: 1.2 });
  const poured = await volume();
  expect(poured).toBeCloseTo(1.2 * 40 * TICK, 0);

  const [x, z] = [PAGE.width / 2 - 0.05, PAGE.depth / 2 - 0.05];
  run(20, { finger: d.vec2f(0, -z), push: d.vec2f(0, -8) });
  run(20, { finger: d.vec2f(-x, 0), push: d.vec2f(-8, 0) });
  run(20, { finger: d.vec2f(x, 0), push: d.vec2f(8, 0) });
  expect(Math.abs((await volume()) / poured - 1)).toBeLessThan(0.002);
});

it('holds the water behind the lip, and lets it out once the lip has sunk', async () => {
  gpu = await gpuRoot();
  const { run, volume } = lake(gpu);
  run(60, { rain: 3 });
  const poured = await volume();
  run(150, {});
  const held = await volume();
  expect(held / poured).toBeGreaterThan(0.98);
  // A sheet this thin takes its time: the outflow is a wave as slow as the water is shallow
  run(480, { open: 1 });
  expect((await volume()) / held).toBeLessThan(0.75);
});
