import { createScene } from '../src/forest/scene.ts';
import { describeExample } from './utils/examples.ts';

describeExample('forest', createScene, {
  options: { trees: 40 },
  features: ['indirect-first-instance'],
  gap: 0.05,
  // A bake for each shape while loading, then a culling renderer's colour and shadow pipelines
  // and four kernels, a plain one's pair, the ground, the sky, three bloom passes and the final.
  pipelines: 4 + 6 + 2 + 1 + 1 + 3 + 1,
});
