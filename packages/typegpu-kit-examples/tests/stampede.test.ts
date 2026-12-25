import { createScene } from '../src/stampede/scene.ts';
import { describeExample } from './utils/examples.ts';

describeExample('stampede', createScene, {
  gap: 0.05,
  options: { count: 256, random: () => 0.5 },
  features: ['indirect-first-instance'],
  pipelines: 48,
});
