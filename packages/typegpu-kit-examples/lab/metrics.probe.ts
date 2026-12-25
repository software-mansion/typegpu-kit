// What an average steady frame of each example costs on recordingRoot, before (lab/old) and after.
// EXAMPLES=platformer,fishtank vitest run --config lab/vitest.config.mts metrics
import { it } from 'vitest';
import { offscreenSurface, recordingRoot } from '@typegpu/kit/testing';
import { driven, fromDisk } from '../tests/utils/examples.ts';

const names = (
  process.env.EXAMPLES ??
  'platformer,fishtank,night-market,stampede,skeletons,fireworks,falling-sand,sph-sculpt,open-roads,lattice,dominoes,solar-system'
).split(',');
const FRAMES = 60;

const hosts = {
  before: () => import('./old/packages/typegpu-kit-examples/src/hosts.ts'),
  after: () => import('../src/hosts.ts'),
};
const kits = {
  before: () => import('./old/packages/typegpu-kit/src/frames.ts'),
  after: () => import('../../typegpu-kit/src/frames.ts'),
};

it.each(names)('%s', async (name) => {
  for (const which of ['before', 'after'] as const) {
    try {
      const { create } = await hosts[which]();
      const frames = await kits[which]();
      const { root, log } = recordingRoot({ features: ['indirect-first-instance'] });
      const surface = offscreenSurface(root, { width: 64, height: 36, format: 'bgra8unorm' });
      const scene = await create(name, root, surface, fromDisk, {});
      const loop = frames.create(root, scene.frame as never);
      const { warmUp, run } = driven(loop as never, scene.ready);
      await warmUp();
      await run(30);
      const from = {
        writes: log.writes.length,
        events: log.events.length,
        state: log.state.length,
      };
      await run(FRAMES);
      const writes = log.writes.slice(from.writes);
      const events = log.events.slice(from.events);
      const per = (count: number) => (count / FRAMES).toFixed(1).padStart(7);
      const of = (test: RegExp) => per(events.filter((event) => test.test(event)).length);
      const storage = log.alive({ uniforms: false }).filter((entry) => entry.startsWith('[Buffer'));
      console.log(
        `${name.padEnd(13)} ${which.padEnd(6)} writes ${per(writes.length)}  KB ${per(writes.reduce((sum, { size }) => sum + size, 0) / 1024)}` +
          `  dispatches ${of(/^dispatch/)}  copies ${of(/^copy|^clear/)}  draws ${of(/^draw/)}` +
          `  buffers ${storage.length} (all ${log.buffers})  pipelines ${log.pipelines}`,
      );
      loop.destroy();
      scene.destroy?.();
    } catch (error) {
      console.log(name, which, 'FAILED', (error as Error).stack?.slice(0, 900));
    }
  }
});
