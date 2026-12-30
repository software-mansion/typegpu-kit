// The whale: one great leap over the bezel, then it swims through the table

import { WRAP } from './bits.ts';
import type { Decals } from './decals.ts';
import { TABLE } from './device.ts';
import { createFigure } from './figures.ts';
import type { Shapes } from './models.ts';
import { addPart, between, mix, rotated, smooth, standing, times, turn, type Bits } from './rig.ts';
import type { Vec3 } from './shapes.ts';
import { beside, GEARS, leap, onward, type World } from './ways.ts';

/** How far beyond the case it swims, and where it comes up: at the front left and the back right. */
const LANE = { front: 1.2, back: 0.75 };
const WAVES = { at: 2.3, apart: 3.5 };

/** Seconds it lets the others go first on the way back. */
const HOLD = 0.25;

/** How high it is at an angle round the case, above the table when positive. */
const wave = (angle: number) =>
  (Math.cos(((angle - WAVES.at) * Math.PI * 2) / WAVES.apart) - 0.3) / 0.7;

const swim = (angle: number): Vec3 => {
  const [x, z] = beside(angle, mix(LANE.back, LANE.front, smooth(-0.3, 0.7, Math.sin(angle))));
  const lift = wave(angle);
  return [x, TABLE + lift * (lift > 0 ? 1.45 : 1.1) - 0.1, z];
};

/** Adds the whale, which splashes on `decals`. */
export function createWhale(bits: Bits, shapes: Shapes, decals: Decals) {
  const figure = createFigure(bits, shapes, 'whale');
  let progress = 0;
  /** Seconds since the spring called everyone back. */
  let held = HOLD;
  /** Its nose and its tail, and whether each is over the table. */
  const ends = [
    { reach: 0.85, over: true },
    { reach: -1, over: true },
  ];
  const spray = Array.from({ length: 26 }, (_, k) => ({
    part: addPart(bits, shapes.ball, { size: 0.03 + (k % 4) * 0.014, wrap: WRAP.round, tone: 1 }),
    at: [0, 0, 0] as Vec3,
    age: 9,
    turn: k * 2.4,
    push: 0.7 + ((k * 7) % 10) / 10,
  }));

  /** Throws up a splash and rings on the table. */
  const splash = (x: number, z: number, size: number) => {
    decals.drop(x, z, size);
    for (const drop of spray) {
      drop.at = [x, TABLE, z];
      drop.age = 0;
    }
  };

  return {
    /** Whether it is in the screen. */
    get home() {
      return progress === 0;
    },

    update({ dt, gone, out, unwinding, middle, radius, within }: World) {
      held = unwinding ? held + dt : out > 0.2 ? 0 : HOLD;
      progress = onward(progress, dt, 1, held < HOLD ? Infinity : 0.9, out > 0.2 && !unwinding);
      const w = progress;
      const way = 2.5 - gone * 0.115;
      const den: Vec3 = [middle[0], middle[1] + radius * 0.55, middle[2] + radius * 0.6];
      const from = swim(way + 0.02);
      const to = swim(way - 0.02);
      const t = smooth(0, 1, w);
      const at = leap(den, swim(way), t, 2.3);
      const step: Vec3 = [to[0] - from[0], to[1] - from[1], to[2] - from[2]];
      const flat = Math.hypot(step[0], step[2]);
      const swimming = times(
        turn(1, Math.atan2(step[0], step[2])),
        turn(0, -Math.atan2(step[1], flat) * 0.85),
      );
      const [ex, , ez] = swim(way);
      const diving = times(
        turn(1, Math.atan2(ex - den[0], ez - den[2])),
        turn(0, mix(-1.0, 0.85, w)),
      );
      const turned = between(diving, swimming, smooth(0.75, 1, w));
      const scale = mix(0.16, 1.22, smooth(0, 0.7, w)) * (w > 0 ? 1 : 0);
      figure.draw({
        at,
        turned,
        scale,
        inside: w < 0.14 ? within : 0,
        pull: unwinding ? Math.sin(Math.PI * w) * 0.5 : 0,
        stride: gone * GEARS.stride * 0.45,
        up: 1,
      });
      // The nose throws up the splash, whichever way it goes. The tail leaves only rings
      const ahead = rotated(turned, [0, 0, scale]);
      ends.forEach((end) => {
        const over = at[1] + ahead[1] * end.reach > TABLE;
        const [x, z] = [at[0] + ahead[0] * end.reach, at[2] + ahead[2] * end.reach];
        if (over !== end.over && w > 0.5 && !unwinding) {
          if (end.reach > 0) splash(x, z, 1.25);
          else decals.drop(x, z, 0.8);
        }
        end.over = over;
      });

      for (const drop of spray) {
        drop.age += dt;
        const [x, y, z] = drop.at;
        const s = drop.age;
        const height = y + (2.6 + drop.push) * s - 5.2 * s * s;
        const r = 0.35 + s * drop.push;
        const shown = height > TABLE - 0.1 && s < 2 ? 1 : 0;
        drop.part.put(
          standing([x + Math.cos(drop.turn) * r, height, z + Math.sin(drop.turn) * r], shown),
          [0, 0, 0],
        );
      }
    },
  };
}
