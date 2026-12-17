import { createScene } from '../src/jump-flood/scene.ts';
import { describeExample } from './utils/examples.ts';

describeExample('jump-flood', createScene, { pipelines: 6 });
