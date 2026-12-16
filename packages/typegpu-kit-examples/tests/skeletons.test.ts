import { census } from '@typegpu/kit/debug';
import { offscreenSurface, recordingRoot } from '@typegpu/kit/testing';
import { expect, it } from 'vitest';
import { filesOf } from '../src/hosts.ts';
import { createScene, type SceneOptions } from '../src/skeletons/scene.ts';
import { describeExample, fromDisk } from './utils/examples.ts';

describeExample('skeletons', createScene, {
  // The meshes' bakes and the poses' kernel; the grid's seven kernels, the machine's and the
  // march's; the flames' and the smoke's four each; the colour pipelines of the yard, the walls
  // and the braziers' iron for each look of the pool, and the horde's; four culling kernels;
  // the shadow pipelines of the horde, the walls and the iron; the sky, the two particle
  // drawings, three bloom passes and the final
  pipelines: 7 + 9 + 8 + (9 + 3) + 4 + 6 + (1 + 2) + 3 + 1,
  options: { count: 8 },
  features: ['indirect-first-instance'],
  gap: 0.05,
});

it('binds at most 8 storage buffers a stage, the machine step 8 of them', async () => {
  const files = (await filesOf('skeletons', fromDisk)) as SceneOptions;
  const { root } = recordingRoot({ features: ['indirect-first-instance'] });
  const counted = census.create(root);
  const surface = offscreenSurface(root, { width: 64, height: 36, format: 'bgra8unorm' });
  const scene = await createScene(root, surface, { ...files, count: 8 });

  expect(counted.overBudget).toEqual([]);
  const step = counted.pipelines.find(({ label }) => label === 'Doing_stepping')!;
  const storage = step.bindings.filter(({ kind }) => kind === 'storage');
  expect(storage).toHaveLength(8);

  scene.destroy();
  counted.destroy();
});
