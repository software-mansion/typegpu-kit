import { createScene } from '../src/splat-world/scene.ts';
import { describeExample } from './utils/examples.ts';

describeExample('splat-world', createScene, { pipelines: 18 });
