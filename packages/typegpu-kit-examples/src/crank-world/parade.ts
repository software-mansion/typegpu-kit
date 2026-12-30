// The planet and everyone on it. All of it follows from how far the crank has turned and how far
// the world is out

import type { meshPool } from '@typegpu/kit';
import { createCloud } from './cloud.ts';
import { createDecals } from './decals.ts';
import { createShapes } from './models.ts';
import { createPlanet } from './planet.ts';
import { clamp, mix, turn, type Bits } from './rig.ts';
import { createSettlers } from './settlers.ts';
import type { Vec3 } from './shapes.ts';
import { GEARS, type World } from './ways.ts';
import { createWhale } from './whale.ts';

/** The planet in the screen and out of it: its radius, and its middle's height once out. */
const PLANET = { small: 0.76, large: 0.99, height: 0.26, depth: 1.05 };
/** The planet's spring, stiffness and damping, on the way out and on the way back. */
const OUTWARDS = { stiff: 42, damp: 9 };
const BACK = { stiff: 90, damp: 17 };

export interface Moment extends Pick<World, 'dt' | 'angle' | 'out' | 'unwinding'> {
  /** The unit direction the eye looks in, through the screen's middle. */
  readonly looking: Vec3;
}

export function createParade(bits: Bits, pool: meshPool.MeshPool) {
  const shapes = createShapes(pool);
  const planet = createPlanet(bits, pool);
  const decals = createDecals(bits, pool, 6);
  const settlers = createSettlers(bits, shapes, decals);
  const whale = createWhale(bits, shapes, decals);
  const cloud = createCloud(bits, shapes);

  let risen = 0.5;
  let climbing = 0;

  return {
    /** How far the planet is out of the screen, from 0 to 1. */
    get risen() {
      return risen;
    },

    update({ dt, angle, out, unwinding, looking }: Moment) {
      // Springs out past its size and settles, and drops back faster
      const { stiff, damp } = unwinding ? BACK : OUTWARDS;
      climbing += ((out - risen) * stiff - climbing * damp) * dt;
      risen = clamp(risen + climbing * dt, 0, 1.12);
      const radius = mix(PLANET.small, PLANET.large, risen);
      // In, it hangs on the line of sight, so it rises straight at the eye and stays centred
      const deep = PLANET.depth / Math.max(-looking[1], 0.2);
      const middle: Vec3 = [
        looking[0] * deep * (1 - risen),
        mix(looking[1] * deep, PLANET.height, risen),
        looking[2] * deep * (1 - risen),
      ];
      const world: World = {
        dt,
        angle,
        out,
        unwinding,
        middle,
        radius,
        spun: turn(0, angle * GEARS.roll),
        within: risen < 0.22 ? 2 : 1,
        facingUs: turn(1, Math.atan2(-looking[0], -looking[2])),
      };
      planet.update(world);
      settlers.update(world);
      whale.update(world);
      cloud.update(world);
      decals.update(dt * (unwinding ? 2 : 1));
    },
  };
}
