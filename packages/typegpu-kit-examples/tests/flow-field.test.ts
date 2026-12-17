import { createScene } from '../src/flow-field/scene.ts';
import { describeExample } from './utils/examples.ts';

describeExample('flow-field', createScene, { pipelines: 3 });
