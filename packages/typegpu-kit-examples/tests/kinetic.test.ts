import { createScene } from '../src/kinetic/scene.ts';
import { describeExample } from './utils/examples.ts';

describeExample('kinetic', createScene, { pipelines: 17 });
