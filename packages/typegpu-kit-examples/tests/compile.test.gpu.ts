import { frames, scope } from '@typegpu/kit';
import { offscreenSurface } from '@typegpu/kit/testing';
import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { it } from 'vitest';
import { create } from '../src/hosts.ts';
import { examples } from '../src/index.ts';
import { fromDisk } from './utils/examples.ts';

type Run = [title: string, key: string, options: object, features: readonly string[]];

/**
 * What `looks.test.gpu.ts` leaves out: the examples whose card changes their options, as their
 * pages run them, every example on a device without the features it uses, the jump flood without
 * immediates, and the splats that stream captures.
 */
const runs: Run[] = [
  ...examples
    .filter(({ key, card }) => card && key !== 'splat-world')
    .map(({ key, title, features = [] }): Run => [title, key, {}, features]),
  ...examples
    .filter(({ features }) => features?.length)
    .map(({ key, title }): Run => [`${title}, without its features`, key, {}, []]),
  ['Jump flood, with bind groups', 'jump-flood', { immediates: false }, []],
  ['Splat world', 'splat-world', { capacity: 120_000 }, []],
];

it.each(runs)(
  'runs the frames of %s on a real device',
  async (_, key, options, features) => {
    const root = await gpuRoot({ optionalFeatures: features as GPUFeatureName[] });
    const surface = offscreenSurface(root, { width: 64, height: 36, format: 'bgra8unorm' });
    const its = scope(root);
    const scene = await create(key, its, surface, fromDisk, options);
    const loop = frames.create(root, (frame) => scene.frame(frame));

    // A scene that compiles inside its frames, as behind a page's cover, gets them until it draws,
    // and fails here with the error that stops it.
    const state = { drawing: scene.ready === undefined };
    const ready = scene.ready?.then(() => (state.drawing = true));
    let seconds = 0;
    for (; !state.drawing; seconds += 0.04) {
      loop.run(seconds);
      await Promise.race([ready, new Promise((resolve) => setTimeout(resolve, 10))]);
    }

    for (const end = seconds + 0.12; seconds < end; seconds += 0.04) loop.run(seconds);
    await root.device.queue.onSubmittedWorkDone();

    scene.destroy?.();
    its.destroy();
    root.destroy();
  },
  // The quiver trees read four scans.
  20_000,
);
