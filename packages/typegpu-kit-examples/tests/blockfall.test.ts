import { createScene } from '../src/blockfall/scene.ts';
import { describeExample } from './utils/examples.ts';

describeExample('blockfall', createScene, {
  // The bakes of the rounded box, the plinth and the chips' box; the blocks, chips, backdrop, well
  // and ghosts; the blocks and chips in the prepass and both shadows; the occlusion's two passes;
  // the spawn, step, draw and live lists of the embers and the dust; three bloom passes and the
  // final pass.
  pipelines: 30,
});
