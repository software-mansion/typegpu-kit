import { createScene } from '../src/benthos/scene.ts';
import { describeExample } from './utils/examples.ts';

describeExample('benthos', createScene, {
  // The noise table's fill, the water, the snow's spawn, step, two compacting kernels and draw,
  // three bloom passes and the final pass.
  pipelines: 11,
});
