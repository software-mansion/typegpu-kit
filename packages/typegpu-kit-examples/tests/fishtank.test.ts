import { createScene } from '../src/fishtank/scene.ts';
import { describeExample } from './utils/examples.ts';

describeExample('fishtank', createScene, {
  // 40 frames a second, so the first frame after the warm-up steps once.
  gap: 0.025,
  // Pellets, crumbs and bubbles each compact with two kernels. The grid's seven kernels and the
  // steering, the crumbling, two particle kernels each for crumbs and bubbles, a colour and a
  // shadow pipeline for the school, pellets, crumbs, bubbles, sand, three bloom passes and the
  // final pass. At creation, a kernel filled the noise cache and four baked the meshes.
  pipelines: 34,
});
