import { createScene } from '../src/raymarch/scene.ts';
import { describeExample } from './utils/examples.ts';

describeExample('raymarch', createScene, {
  // The march, the final pass into the picture FXAA reads and into the surface, and FXAA
  pipelines: 4,
});
