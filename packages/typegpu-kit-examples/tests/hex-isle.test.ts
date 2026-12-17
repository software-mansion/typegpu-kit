import { createScene } from '../src/hex-isle/scene.ts';
import { describeExample } from './utils/examples.ts';

describeExample('hex-isle', createScene, {
  // The island is a colour, a shadow and a depth pipeline for all of its 23 meshes, with no device
  // feature. Then the depth of field's five passes, three bloom passes and
  // the final pass.
  pipelines: 3 + 5 + 3 + 1,
});
