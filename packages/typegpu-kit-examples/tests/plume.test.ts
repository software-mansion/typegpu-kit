import { expect, it } from 'vitest';
import { createScene } from '../src/plume/scene.ts';
import { describeExample } from './utils/examples.ts';

describeExample(
  'plume',
  createScene,
  { pipelines: 36, features: ['texture-formats-tier1'] },
  (build) => {
    it('rotates the scan when dragging on it, orbits elsewhere, and spins cleanly without allocations', async () => {
      const { log, scene, run, warmUp } = await build();
      await warmUp();
      await run(2);

      // Center of the apple sits slightly left of screen center (target.x = 0.14)
      scene.pointing.drag(0.43, 0.5, true);
      scene.pointing.drag(0.58, 0.35, false);
      scene.pointing.end();
      expect(scene.settings.values.objectYaw).not.toBe(0);
      expect(scene.settings.values.objectPitch).not.toBe(0);

      // Dragging in the void orbits the camera instead
      const startYaw = scene.view.goal.yaw;
      scene.pointing.drag(0.9, 0.9, true);
      scene.pointing.drag(0.75, 0.85, false);
      scene.pointing.end();
      expect(scene.view.goal.yaw).not.toBe(startYaw);

      // Spinning continuously re-voxelizes each frame with zero GPU allocations
      scene.settings.values.spinScan = true;
      await run(2);
      const counts = log.counts();
      await run(3);
      expect(log.counts()).toEqual(counts);

      scene.pointing.press();
      scene.settings.actions?.['reset scan']?.();
      expect(scene.settings.values.objectYaw).toBe(0);
      expect(scene.settings.values.objectPitch).toBe(0);
      expect(scene.settings.values.spinScan).toBe(false);

      scene.destroy();
    });
  },
);
