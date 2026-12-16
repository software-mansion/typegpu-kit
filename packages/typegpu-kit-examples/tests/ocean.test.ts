import { createScene } from '../src/ocean/scene.ts';
import { describeExample } from './utils/examples.ts';

describeExample('ocean', createScene, {
  // The example's 20: waves 5, atmosphere 4, clouds 6, foam 3, sea and sky 2; the kit's 10 for
  // the environment, bloom, metering and the final pass
  pipelines: 30,
});
