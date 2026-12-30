// The planet and everyone on it. All of it follows from how far the crank has turned and how far
// the world is out

import type { meshPool } from '@typegpu/kit';
import { WRAP } from './bits.ts';
import { TABLE } from './device.ts';
import { createFigure } from './figures.ts';
import { createGlove } from './glove.ts';
import { createDecals } from './decals.ts';
import { createShapes, type Shapes } from './models.ts';
import { createPlanet } from './planet.ts';
import { addPart, clamp, mix, smooth, standing, turn, type Bits } from './rig.ts';
import { createSettlers } from './settlers.ts';
import type { Vec3 } from './shapes.ts';
import { GEARS, leap, onward, rim, type World } from './ways.ts';
import { createWhale } from './whale.ts';

/**
 * The planet in the screen and out of it: its radius, and its middle's height once out. In, it hangs `low` in the
 * picture, `depth` under the glass, so whoever stands on top is on the screen too.
 */
const PLANET = { small: 0.6, large: 0.99, height: 0.26, depth: 1.1, low: 0.3 };
const TAU = Math.PI * 2;
/** The planet's spring, stiffness and damping, on the way out and on the way back. */
const OUTWARDS = { stiff: 42, damp: 9 };
const BACK = { stiff: 90, damp: 17 };

/** Adds a cloud that hangs over the case and rains on it. */
function createCloud(bits: Bits, shapes: Shapes) {
  const figure = createFigure(bits, shapes, 'cloud');
  let progress = 0;
  const rain = Array.from({ length: 14 }, () =>
    addPart(bits, shapes.drop, { size: [0.022, 0.13, 0.022], wrap: WRAP.round, tone: 0 }),
  );

  return {
    update({ dt, gone, out, unwinding, middle, radius, within }: World) {
      progress = onward(progress, dt, 1.6, 0.8, out > 0.4 && !unwinding);
      const c = smooth(0, 1, progress);
      const drift = 4.35 - gone * 0.02;
      const sky: Vec3 = [Math.cos(drift) * 1.5, 1.35, Math.sin(drift) * 1.25 + 0.2];
      const low: Vec3 = [
        middle[0] - radius * 0.4,
        middle[1] + radius * 1.02,
        middle[2] + radius * 0.35,
      ];
      const cloudAt = leap(low, sky, c, 0.4);
      const cloudSize = mix(radius * 0.5, 1.25, c);
      figure.draw({
        at: cloudAt,
        turned: turn(1, -0.4),
        scale: cloudSize,
        inside: c < 0.2 ? within : 0,
        pull: unwinding ? Math.sin(Math.PI * c) * 0.5 : 0,
        stride: 0,
        up: 0,
      });
      rain.forEach((drop, k) => {
        const fall = (((gone * 0.16 + k * 0.618) % 1) + 1) % 1;
        const x = cloudAt[0] + Math.cos(k * 2.4) * 0.34 * Math.sqrt((k + 1) / 14) * cloudSize;
        const z = cloudAt[2] + Math.sin(k * 2.4) * 0.2 * cloudSize;
        const inCase = Math.hypot(x, z) < rim(-Math.atan2(z, x));
        // Drops that meet the planet end on it
        const over = radius ** 2 - (x - middle[0]) ** 2 - (z - middle[2]) ** 2;
        const crown = over > 0 ? middle[1] + Math.sqrt(over) : -Infinity;
        const floor = Math.max(inCase ? 0 : TABLE, crown);
        drop.put(
          standing([x, mix(cloudAt[1] - 0.2, floor, fall), z], 1),
          [0, 0, 0],
          undefined,
          smooth(0.8, 1, c),
        );
      });
    },
  };
}

export interface Moment extends Pick<World, 'dt' | 'angle' | 'out' | 'unwinding'> {
  /** Whether a hand turns the crank. */
  readonly handled: boolean;
  /** The unit direction the eye looks in, through the screen's middle. */
  readonly looking: Vec3;
}

/** Everyone goes into `bits`, and the sky and what is made of light, which cast no shadow, into `glows`. */
export function createParade(bits: Bits, glows: Bits, pool: meshPool.MeshPool) {
  const shapes = createShapes(pool);
  const planet = createPlanet(bits, glows, pool);
  const decals = createDecals(glows, pool, 6);
  const settlers = createSettlers(bits, shapes, decals);
  const whale = createWhale(bits, shapes, decals);
  const cloud = createCloud(bits, shapes);
  const glove = createGlove(bits, shapes);

  let risen = 0;
  let climbing = 0;
  /** The crank's angle when everyone was last at home. */
  let home = 0;
  /** Radians the planet has settled by at rest, so that the lighthouse stands on top. */
  let settled = 0;

  return {
    /** How far the planet is out of the screen, from 0 to 1. */
    get risen() {
      return risen;
    },

    /** How far each of the lid's buttons is stepped on, from 0 to 1. */
    get steps() {
      return settlers.steps;
    },

    update({ dt, angle, out, unwinding, handled, looking }: Moment) {
      if (settlers.home && whale.home) {
        home = angle;
        if (!handled && !unwinding) {
          const off = angle * GEARS.roll + settled;
          settled -= (off - TAU * Math.round(off / TAU)) * (1 - Math.exp(-dt * 4));
        }
      }
      // Springs out past its size and settles, and drops back faster
      const { stiff, damp } = unwinding ? BACK : OUTWARDS;
      climbing += ((out - risen) * stiff - climbing * damp) * dt;
      risen = clamp(risen + climbing * dt, 0, 1.12);
      const radius = mix(PLANET.small, PLANET.large, risen);
      // In, it hangs near the line of sight, so it rises straight at the eye
      const deep = PLANET.depth / Math.max(-looking[1], 0.2);
      const tilt = Math.max(Math.hypot(looking[0], looking[2]), 0.1);
      const away = deep + (PLANET.low * looking[1]) / tilt;
      const middle: Vec3 = [
        looking[0] * away * (1 - risen),
        mix(looking[1] * deep - tilt * PLANET.low, PLANET.height, risen),
        looking[2] * away * (1 - risen),
      ];
      const world: World = {
        dt,
        angle,
        gone: angle - home,
        out,
        unwinding,
        middle,
        radius,
        spun: turn(0, angle * GEARS.roll + settled),
        within: risen < 0.22 ? 2 : 1,
        facingUs: turn(1, Math.atan2(-looking[0], -looking[2])),
      };
      planet.update(world);
      settlers.update(world);
      whale.update(world);
      cloud.update(world);
      glove.update(dt, angle, handled);
      decals.update(dt * (unwinding ? 2 : 1));
    },
  };
}
