import { createScene } from '../src/spider/scene.ts';
import { describeExample } from './utils/examples.ts';

describeExample('spider', createScene, {
  gap: 0.05,
  // The ground's heights and a bake for each of the seven meshes while loading, a colour and a
  // shadow pipeline for the spider, a colour pipeline for the ground, three bloom passes and
  // the final pass.
  pipelines: 1 + 7 + 3 + 3 + 1,
});
