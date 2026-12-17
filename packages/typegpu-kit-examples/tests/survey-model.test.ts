import { createScene } from '../src/survey-model/scene.ts';
import { describeExample } from './utils/examples.ts';

describeExample('survey-model', createScene, {
  // A bake for each of the plinth's three meshes, three scene and two shadow pipelines, the trace,
  // the measure and the move, the resolve, the bloom's three and the final pass
  pipelines: 3 + 3 + 2 + 3 + 1 + 3 + 1,
});
