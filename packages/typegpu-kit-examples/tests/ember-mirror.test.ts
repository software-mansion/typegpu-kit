import { createScene } from '../src/ember-mirror/scene.ts';
import { describeExample } from './utils/examples.ts';

describeExample('ember-mirror', createScene, { pipelines: 13 });
