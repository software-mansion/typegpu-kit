import { createScene } from '../src/censer/scene.ts';
import { describeExample } from './utils/examples.ts';

describeExample('censer', createScene, { pipelines: 20, features: ['texture-formats-tier1'] });
