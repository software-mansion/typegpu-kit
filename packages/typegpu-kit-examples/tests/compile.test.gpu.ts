import { frames } from '@typegpu/kit';
import { offscreenSurface } from '@typegpu/kit/testing';
import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { it } from 'vitest';
import { create } from '../src/hosts.ts';
import { examples } from '../src/index.ts';
import { fromDisk } from './utils/examples.ts';

/**
 * What `looks.test.gpu.ts` leaves out: the examples on a device without the features they use, the
 * jump flood without immediates, and the splats that stream captures.
 */
const runs: [title: string, key: string, options: object][] = [
  ...examples
    .filter(({ features }) => features?.length)
    .map(({ key, title }): [string, string, object] => [`${title}, without its features`, key, {}]),
  ['Jump flood, with bind groups', 'jump-flood', { immediates: false }],
  ['Splat world', 'splat-world', { capacity: 120_000 }],
];

it.each(runs)(
  'runs the frames of %s on a real device',
  async (_, key, options) => {
    const root = await gpuRoot();
    const surface = offscreenSurface(root, { width: 64, height: 36, format: 'bgra8unorm' });
    const scene = await create(key, root, surface, fromDisk, options);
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
    root.destroy();
  },
  // The quiver trees read four scans.
  20_000,
);
