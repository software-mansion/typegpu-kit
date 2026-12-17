import { createScene } from '../src/classroom/scene.ts';
import { describeExample } from './utils/examples.ts';

describeExample('classroom', createScene, { pipelines: 18 });
