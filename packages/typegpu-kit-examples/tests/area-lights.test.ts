import { expect, it } from 'vitest';
import { createScene } from '../src/area-lights/scene.ts';
import { describeExample } from './utils/examples.ts';

describeExample(
  'area-lights',
  createScene,
  {
    features: ['indirect-first-instance'],
    pipelines: 19,
  },
  (build) => {
    it('draws four layers for each doorway, and no shadow pass while they are off', async () => {
      const { log, scene, run } = await build();
      const passes = async () => {
        await run(2);
        const from = log.events.length;
        await run(1);
        return log.events.slice(from).filter((event) => event === 'begin-render').length;
      };
      const all = await passes();
      Object.assign(scene.settings!.values, { shadows: false });
      // Every layer, the three passes that smooth, and the one that draws depth and normals
      expect(all - (await passes())).toBe(4 * 3 + 3 + 1);
    });
  },
);
