import { createScene } from '../src/robot-arm/scene.ts';
import { describeExample } from './utils/examples.ts';

describeExample('robot-arm', createScene, {
  // A bake for each of the pool's fifteen meshes, the colour, lamp-shadow and prepass pipelines
  // of the five instance sets, the occlusion's two passes, three bloom passes, the final and FXAA
  pipelines: 15 + 5 * 3 + 2 + 3 + 1 + 1,
  gap: 0.05,
});
