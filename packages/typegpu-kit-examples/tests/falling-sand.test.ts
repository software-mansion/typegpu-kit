import { createScene } from '../src/falling-sand/scene.ts';
import { describeExample } from './utils/examples.ts';

describeExample('falling-sand', createScene, { pipelines: 69 });
