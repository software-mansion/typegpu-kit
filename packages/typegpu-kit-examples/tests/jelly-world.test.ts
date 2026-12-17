import { createScene } from '../src/jelly-world/scene.ts';
import { describeExample } from './utils/examples.ts';

describeExample('jelly-world', createScene, {
  features: ['timestamp-query'],
  // The two bakes, the tiles, the noise cache, the march, the label's text, TAA and the final pass.
  pipelines: 8,
});
