import { expect, it } from 'vitest';
import { createScene } from '../src/splat-world/scene.ts';
import { compute, describeExample, pass, recorded } from './utils/examples.ts';

describeExample(
  'splat-world',
  createScene,
  (build) => {
    it('sorts the streamed splats and draws the sky, world and final pass', async () => {
      const { log, next } = await build({ capacity: 120_000 });
      next(0.1);
      const steady = recorded(log, () => next(0.1));
      expect(steady).toEqual([
        ...compute(12),
        ...pass('draw', 'draw-indirect'),
        ...pass('draw'),
        'submit',
      ]);
    });

    it('walks with WASD, looks with drag and switches hooks without allocating', async () => {
      const { log, scene, next } = await build({ capacity: 120_000 });
      next(0.1);
      const before = log.counts();
      const settings = scene.settings!;
      settings.values.effect = 'collision';
      settings.values.splatScale = 0.6;
      settings.write?.('splatScale');
      settings.actions?.['send scan wave']?.();
      scene.ui?.walk.forward.press();
      scene.pointing?.drag?.(0.5, 0.5, true);
      scene.pointing?.drag?.(0.6, 0.48, false);
      scene.pointing?.press?.(0.5, 0.5);
      for (let i = 0; i < 30; i++) next(1 / 60);
      scene.ui?.walk.forward.release();
      expect(log.counts()).toEqual(before);
    });
  },
  { pipelines: 15 },
);
