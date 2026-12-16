import { createScene } from '../src/lattice/scene.ts';
import { describeExample } from './utils/examples.ts';

describeExample('lattice', createScene, {
  // A frame every 0.05 s takes three steps of the embers.
  gap: 0.05,
  // The sky, the lattice turned by its history and by a plain uniform, the embers' spawn, step,
  // lists (2) and draw into the scene and into it without motion, the resolves at the drawn
  // size and up to the canvas's, the bloom's 3, the final pass, and the motion and depth views.
  pipelines: 17,
});
