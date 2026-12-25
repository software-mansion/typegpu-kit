import { createScene } from '../src/quiver-trees/scene.ts';
import { describeExample } from './utils/examples.ts';

describeExample('quiver-trees', createScene, {
  options: { count: 60 },
  features: ['indirect-first-instance'],
  gap: 0.05,
  // While loading, the ground's bake, and four captures, each of four kernels fitting the
  // sphere, one drawing the views and two making the mipmaps; the ground's noise cache; the ground
  // in the pool's one-sided and two-sided looks; the trees and boulders in those and as cards, each
  // a depth, a colour and a shadow pipeline, and in the two looks alone without impostors, with
  // four kernels each; three bloom passes and the final.
  pipelines: 1 + 4 * (5 + 2) + 1 + 2 + (3 * 3 + 4) + (2 * 2 + 4) + 3 + 1,
});
