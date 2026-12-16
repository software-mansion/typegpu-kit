import { createScene } from '../src/turntable/scene.ts';
import { describeExample } from './utils/examples.ts';

describeExample('turntable', createScene, { pipelines: 15 });
