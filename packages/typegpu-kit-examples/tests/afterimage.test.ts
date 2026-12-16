import { createScene } from '../src/afterimage/scene.ts';
import { describeExample } from './utils/examples.ts';

describeExample('afterimage', createScene, { pipelines: 10 });
