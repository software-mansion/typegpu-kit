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
  return {
    fleet,
    /** Advances one fixed step with the first `count` files of `fleet.live`. */
    step(pass: TgpuComputePass, count: number) {
      bodies.meet(pass);
      if (count > 0) air.take(pass);
      for (let k = 0; k < SUBSTEPS; k++) {
        if (count > 0) {
          air.blow(pass, count);
          air.drift(pass, count);
          cloth.solve(pass, count);
        }
        bodies.swing(pass);
      }
    },
    /** Readies what the canopies are drawn with. */
    prepare(pass: TgpuComputePass, count: number) {
      if (count > 0) air.smooth(pass, count);
    },
  };
}
