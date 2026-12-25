import { createScene } from '../src/quiver-trees/scene.ts';
import { describeExample } from './utils/examples.ts';

describeExample('quiver-trees', createScene, {
  options: { count: 60 },
  features: ['indirect-first-instance'],
  gap: 0.05,
  // While loading, the ground's bake, and four captures, each of four kernels fitting the
  // sphere, one drawing the views and two making the mipmaps; the ground's noise cache; the ground's
  // surface, and the models' look it could show; the trees and boulders that fade, those that don't
  // and their cards, each a depth and a colour pipeline, and two for shadows, with four kernels;
  // the same in colour for the set without cards, one for shadows and four kernels; three bloom
  // passes and the final.
  pipelines: 1 + 4 * (5 + 2) + 1 + 2 + (3 * 2 + 2 + 4) + (3 + 1 + 4) + 3 + 1,
});
