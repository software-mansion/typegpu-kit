import { expect, it, vi } from 'vitest';
import { createScene } from '../src/turntable/scene.ts';
import { compute, describeExample, pass, recorded } from './utils/examples.ts';

describeExample(
  'turntable',
  createScene,
  (build) => {
    it('sorts the splats, casts their shadow onto the plinth and draws the scene', async () => {
      const { log, next } = await build({ count: 64 });
      next(0.1);
      const steady = recorded(log, () => next(0.1));
      expect(steady).toEqual([
        ...compute(8),
        ...pass('draw-indexed', 'draw-indexed', 'draw-indexed', 'draw'),
        ...pass('draw-indexed', 'draw-indexed', 'draw-indexed', 'draw', 'draw-indirect'),
        ...pass('draw'),
        'submit',
      ]);
    });

    it('swings the light, rescales ellipsoids, turns and materializes without allocating', async () => {
      const { log, scene, next } = await build({ count: 64 });
      next(0.2);
      const before = log.counts();
      const settings = scene.settings!;
      settings.values.lightAngle = 140;
      settings.write?.('lightAngle');
      settings.values.relight = 0.8;
      settings.values.splatScale = 0.5;
      settings.write?.('splatScale');
      settings.values.orientation = '+Y';
      settings.write?.('orientation');
      settings.actions?.materialize?.();
      for (let i = 0; i < 60; i++) next(1 / 60);
      expect(log.counts()).toEqual(before);
    });

    it('swaps in a dropped scan and frees the last one', async () => {
      const { log, scene, next } = await build({ count: 64 });
      next(0.1);
      const alive = log.alive({ uniforms: false }).length;
      const splats = scene.settings.readouts?.splats;
      expect(splats?.()).toBe(1);

      const two = new Uint8Array(64).fill(255, 24, 28);
      two.fill(255, 56, 60);
      await scene.ui.splat({ name: 'two.splat', bytes: two });
      next(0.1);
      expect(splats?.()).toBe(2);

      scene.settings.actions?.['restore register']();
      await vi.waitFor(() => expect(splats?.()).toBe(1));
      next(0.1);
      expect(log.alive({ uniforms: false })).toHaveLength(alive);
    });
  },
  { pipelines: 15 },
);
