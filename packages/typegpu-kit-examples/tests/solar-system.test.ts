import { createScene } from '../src/solar-system/scene.ts';
import { describeExample } from './utils/examples.ts';

describeExample('solar-system', createScene, {
  // The sky, the bodies, the belt, the orbits, the tails and the labels, the comets' and the
  // planets' kernels, the pick, the bloom's three and the final pass, and the two meshes' bakes.
  pipelines: 15,
});
