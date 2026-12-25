import { frames, scope } from '@typegpu/kit';
import type { CreateScene, Scene } from '@typegpu/kit/hosting';
import { offscreenSurface } from '@typegpu/kit/testing';
import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { describe, it } from 'vitest';
import type { Loading } from 'typegpu-kit-examples/contract';
import { fromDisk } from 'typegpu-kit-examples/testing';

/** Every figure's scene, by its file; each must run with no options, or with what its `load` reads. */
const scenes = import.meta.glob<{
  createScene: CreateScene<object | undefined, Scene>;
  load?: (loading: Loading) => Promise<object>;
}>('../src/components/viz/*.scene.ts', { eager: true });

// Culled instances draw indirectly with indirect-first-instance, which nearly every device has for
// a program that asks, and draw every instance without it.
const devices: [string, GPUFeatureName[]][] = [
  ['with indirect-first-instance', ['indirect-first-instance']],
  ['without it', []],
];

describe.each(devices)('%s', (_name, features) => {
  it.each(Object.entries(scenes))('runs the frames of %s', async (_path, { createScene, load }) => {
    const options = await load?.(fromDisk);
    const root = await gpuRoot({ features });
    const surface = offscreenSurface(root, { width: 64, height: 64, format: 'rgba8unorm' });
    const its = scope(root);
    const scene = await createScene(its, surface, options);
    const loop = frames.create(root, scene.frame);
    for (let i = 0; i < 3; i++) loop.run(i / 60);
    await root.device.queue.onSubmittedWorkDone();
    loop.destroy();
    scene.destroy?.();
    its.destroy();
    root.destroy();
  });
});
