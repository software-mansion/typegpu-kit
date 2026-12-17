import { createScene } from '../src/cloister/scene.ts';
import { describeExample } from './utils/examples.ts';

describeExample('cloister', createScene, { pipelines: 15 });
