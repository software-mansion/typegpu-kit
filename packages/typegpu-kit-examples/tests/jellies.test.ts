import { createScene } from '../src/jellies/scene.ts';
import { describeExample } from './utils/examples.ts';

describeExample('jellies', createScene, {
  // Six drawings, the composite, the swim, trail, pick and startle kernels, the bubbles'
  // kernels, bloom and the final pass
  pipelines: 20,
});
