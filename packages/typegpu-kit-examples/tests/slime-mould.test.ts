import { createScene } from '../src/slime-mould/scene.ts';
import { describeExample } from './utils/examples.ts';

describeExample('slime-mould', createScene, {
  options: { grid: 64, count: 50_000 },
  pipelines: 11,
});
