import { createScene } from '../src/star-map/scene.ts';
import { describeExample } from './utils/examples.ts';

describeExample('star-map', createScene, { options: { count: 256 }, gap: 0.05, pipelines: 8 });
