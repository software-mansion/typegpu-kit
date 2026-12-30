import { expect, it } from 'vitest';
import { createScene } from '../src/soft-delete/scene.ts';
import { building } from './utils/examples.ts';

const build = building('soft-delete', createScene, { options: { files: 24 } });

it('allocates nothing after the first canopy, however many fly and whoever plays', async () => {
  const { log, scene, end, run, warmUp } = await build();
  await warmUp();
  const work = async () => {
    const before = log.events.length;
    await run(1);
    return log.events.length - before;
  };
  const idle = await work();

  // The show lets go of its first file at 0.38 s, and TypeGPU makes the cloth kernels'
  // buffers and bind groups when they first run
  await run(40);
  expect(await work(), 'passes and dispatches with a canopy out').toBeGreaterThan(idle);
  const counts = log.counts();

  // A stroke and a tap in the sky, until the show takes over again
  scene.pointing.drag?.(0.6, 0.6, true);
  scene.pointing.drag?.(0.8, 0.5, false);
  scene.pointing.end?.();
  scene.pointing.press?.(0.7, 0.6);
  await run(800);
  expect(log.counts()).toEqual(counts);

  end();
});
