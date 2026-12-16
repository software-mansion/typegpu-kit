import { createScene } from '../src/sph-sculpt/scene.ts';
import { describeExample } from './utils/examples.ts';

describeExample('sph-sculpt', createScene, {
  features: ['texture-formats-tier1'],
  // Seven clay kernels, six water kernels, eight grid kernels, five render kernels, the noise
  // bake and its cache, the sky's four bake kernels, finish and FXAA
  pipelines: 34,
});
