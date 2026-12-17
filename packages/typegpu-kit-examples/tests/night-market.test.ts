import { createScene } from '../src/night-market/scene.ts';
import { describeExample } from './utils/examples.ts';

describeExample('night-market', createScene, { pipelines: 38 });
