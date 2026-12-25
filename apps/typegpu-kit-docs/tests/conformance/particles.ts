import { cameras, clock, passes, particles, trails } from '@typegpu/kit';
import type { Fixtures } from './harness.ts';

const size = { width: 64, height: 36 };

export const fixtures: Fixtures = {
  'kit/particles': {
    setup: (root) => {
      const view = cameras.orbit(root, { size, target: [0, 0, 0], distance: 5 });
      const sim = clock.fixedStep({ step: 1 / 60 });
      return {
        create: () => {
          const sparks = particles.create(root, { camera: view, capacity: 64, step: sim.step });
          return {
            // No draw: the pipeline a description builds of `drawing` is the description's.
            frame: (frame) => {
              sparks.burst({ count: 8, position: [0, 0, 0], scatter: 1 });
              const pass = frame.encoder.beginComputePass();
              sparks.spawn(pass, frame);
              const steps = sim.update(frame.dt);
              for (let i = 0; i < steps; i++) sparks.step(pass);
              sparks.compact(pass, sim.ahead);
              pass.end();
            },
            destroy: () => sparks.destroy(),
          };
        },
      };
    },
  },

  'kit/trails': {
    setup: (root, surface) => {
      const view = cameras.orbit(root, { size, target: [0, 0, 0], distance: 5 });
      return {
        create: async (others) => {
          // The pass holds the viewport the lines read.
          const canvas = others(() => passes.create(root, { color: surface, camera: view }));
          const wakes = trails.create(root, { capacity: 4, length: 8 });
          canvas.add(wakes.drawing);
          await others(() => canvas.initAsync());
          return {
            frame: (frame) => {
              wakes.write(1, [0, 0, 0, 1, 1, 0]);
              canvas.record(frame);
            },
            destroy: () => {
              wakes.destroy();
              canvas.destroy();
            },
          };
        },
      };
    },
  },
};
