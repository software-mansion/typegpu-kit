import { createScene } from '../src/dominoes/scene.ts';
import { describeExample } from './utils/examples.ts';

describeExample('dominoes', createScene, {
  // The fall, the place, the pick and the push, the sunset and the portrait's paint, the dust's
  // and the bloom's, the occlusion's two and its view, and the drawings with their depth for it.
  pipelines: 25,
});
