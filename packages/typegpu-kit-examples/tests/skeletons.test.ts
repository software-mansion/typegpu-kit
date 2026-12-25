import { census } from '@typegpu/kit/debug';
import { offscreenSurface, recordingRoot } from '@typegpu/kit/testing';
import { expect, it } from 'vitest';
import { filesOf } from '../src/hosts.ts';
import { createScene, type SceneOptions } from '../src/skeletons/scene.ts';
import { fromDisk } from './utils/examples.ts';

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
