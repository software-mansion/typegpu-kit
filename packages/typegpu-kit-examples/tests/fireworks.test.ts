import { createScene } from '../src/fireworks/scene.ts';
import { describeExample } from './utils/examples.ts';

describeExample('fireworks', createScene, {
  options: { random: () => 0.5 },
  gap: 0.05,
  pipelines: 56,
});
