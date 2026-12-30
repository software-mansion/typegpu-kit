import type { TgpuComputePass, TgpuRoot } from 'typegpu';
import { createAir } from './air.ts';
import { createBodies } from './body.ts';
import { createFleet, SUBSTEPS } from './canopy.ts';
import { createCloth } from './cloth.ts';

/** Simulates files on their parachutes: the air, the nylon, the cords and what hangs on them. */
export function createSim(root: TgpuRoot, files: number) {
  const fleet = createFleet(root, files);
  const air = createAir(root, fleet);
  const cloth = createCloth(root, fleet);
  const bodies = createBodies(root, fleet);
  /** One round of every kernel over `count` canopies, those that are `open` first. */
  const round = (pass: TgpuComputePass, count: number, open: number) => {
    air.blow(pass, count);
    air.drift(pass, count);
    cloth.solve(pass, open);
  };
  return {
    fleet,
    /** Runs the canopies' kernels over none, so that TypeGPU binds them before the first opens. */
    warm(pass: TgpuComputePass) {
      air.take(pass);
      round(pass, 0, 0);
      air.smooth(pass, 0);
    },
    /**
     * Advances one fixed step with the first `count` files of `fleet.live`, of which the first `open`
     * have their canopies out of the pack.
     */
    step(pass: TgpuComputePass, count: number, open: number) {
      bodies.meet(pass);
      if (count > 0) air.take(pass);
      for (let k = 0; k < SUBSTEPS; k++) {
        if (count > 0) round(pass, count, open);
        bodies.swing(pass);
      }
    },
    /** Readies what the canopies are drawn with. */
    prepare(pass: TgpuComputePass, count: number) {
      if (count > 0) air.smooth(pass, count);
    },
  };
}
