// Who lives on the planet and walks out of it: the lighthouse, its keeper, the houses and the sheep

import { createFigure, type FigureName } from './figures.ts';
import type { Decals } from './decals.ts';
import { TABLE } from './device.ts';
import type { Shapes } from './models.ts';
import { ground, isWood } from './planet.ts';
import {
  between,
  clamp,
  DRAIN,
  mix,
  rotated,
  smooth,
  times,
  turn,
  type Bits,
  type Pose,
} from './rig.ts';
import type { Vec3 } from './shapes.ts';
import { beside, edge, GEARS, leap, type World } from './ways.ts';

const TAU = Math.PI * 2;

interface Settler {
  readonly who: FigureName;
  /** Its home: radians round the axle from the top towards the front, and along the axle. */
  readonly round: number;
  readonly along: number;
  /** Its size as a share of the planet's radius, and in world units once out. */
  readonly home: number;
  readonly out?: number;
  /** Radians round the case where it gets out, from +x towards the front. */
  readonly at?: number;
  /** How far out the world must be before it dares, and seconds it dawdles on the way back. */
  readonly dares?: number;
  readonly late?: number;
  /** The lane it walks: on the case, or a table lane's distance from the case. */
  readonly lane?: 'case' | number;
}

const SETTLERS: readonly Settler[] = [
  {
    who: 'lighthouse',
    round: 0.62,
    along: -0.18,
    home: 0.85,
    out: 1.7,
    at: 3.75,
    dares: 0.4,
    lane: 0.72,
  },
  {
    who: 'keeper',
    round: 0.95,
    along: 0.35,
    home: 0.52,
    out: 1.0,
    at: 4.35,
    dares: 0.55,
    lane: 0.72,
  },
  { who: 'house', round: 0.2, along: 0.42, home: 0.62, out: 1.15, at: 2.75, dares: 0.6, lane: 0.8 },
  { who: 'house', round: 3.3, along: -0.3, home: 0.55, out: 1.05, at: 1.2, dares: 0.65, lane: 0.7 },
  {
    who: 'sheep',
    round: 1.15,
    along: -0.42,
    home: 0.42,
    out: 0.66,
    at: 2.5,
    dares: 0.3,
    lane: 'case',
  },
  {
    who: 'sheep',
    round: 0.35,
    along: 0.1,
    home: 0.42,
    out: 0.64,
    at: 3.1,
    dares: 0.35,
    lane: 'case',
  },
  {
    who: 'sheep',
    round: -0.4,
    along: -0.35,
    home: 0.42,
    out: 0.86,
    at: 2.2,
    dares: 0.5,
    lane: 0.55,
  },
  { who: 'sheep', round: 1.7, along: 0.15, home: 0.42, out: 0.84, at: 5.6, dares: 0.6, lane: 0.6 },
  {
    who: 'sheep',
    round: 2.4,
    along: 0.4,
    home: 0.42,
    out: 0.86,
    at: 0.5,
    dares: 0.5,
    lane: 0.6,
    late: 0.42,
  },
  { who: 'house', round: 5.2, along: 0.12, home: 0.44 },
  { who: 'house', round: 1.55, along: -0.1, home: 0.4 },
  { who: 'house', round: 2.75, along: -0.42, home: 0.46 },
  ...Array.from({ length: 340 }, (_, k) => ({
    who: 'pine' as const,
    round: (k * 2.399) % TAU,
    along: -0.8 + (1.6 * (k + 0.5)) / 340,
    home: 0.3 + ((k * 7) % 5) * 0.06,
  })).filter(({ round, along }) => isWood(round, along)),
];

/** Settles the planet. The lighthouse throws its beam on `decals`. */
export function createSettlers(bits: Bits, shapes: Shapes, decals: Decals) {
  const settlers = SETTLERS.map((settler) => ({
    ...settler,
    figure: createFigure(bits, shapes, settler.who),
    progress: 0,
    waited: 0,
    flying: false,
    /** Grows it back at home once the screen has swallowed it, from 0 to 1. */
    back: 1,
    base: times(turn(0, settler.round), turn(2, -Math.asin(settler.along))),
    high: ground(settler.round, settler.along),
    /** Where it stood when the screen called it back, and how far out that was. */
    left: { at: [0, 0, 0] as Vec3, progress: 1 },
  }));

  return {
    update({ dt, angle, out, unwinding, middle, radius, spun, within, facingUs }: World) {
      const stride = angle * GEARS.stride;
      const march = angle * GEARS.march;
      for (const settler of settlers) {
        const { round, along, home, figure, lane, left, late, dares = Infinity } = settler;
        const stand = times(spun, settler.base);
        const up = rotated(stand, [0, 1, 0]);
        const high = radius * settler.high;
        const homely: Vec3 = [
          middle[0] + up[0] * high,
          middle[1] + up[1] * high,
          middle[2] + up[2] * high,
        ];
        if (unwinding || out < dares - 0.15) {
          settler.waited += dt;
          // It runs backwards with the crank first, then flies
          if (settler.progress > 0 && settler.waited > (late ?? (along + 0.5) * 0.35)) {
            settler.progress = Math.max(settler.progress - dt / 0.62, 0);
            settler.flying = true;
            settler.back = 0;
          }
        } else if (out > dares || settler.progress > 0) {
          settler.waited = 0;
          settler.progress = Math.min(settler.progress + dt / 1.7, 1);
          // One turned back in mid-flight lands where it left
          if (settler.progress >= left.progress) settler.flying = false;
        }
        const p = settler.progress;
        if (p <= 0 || lane === undefined || settler.at === undefined) {
          settler.flying = false;
          settler.back = Math.min(settler.back + dt * 4, 1);
          figure.draw({
            at: homely,
            turned: times(stand, turn(1, along * 3)),
            scale: home * radius * settler.back,
            inside: within,
            pull: 0,
            stride,
            up: 0,
          });
          continue;
        }

        const course = settler.at + -march * (lane === 'case' ? 1.6 : 1);
        const onCase = lane === 'case';
        const brink = edge(-course);
        const firstR = onCase ? (1.12 + brink) / 2 : 1.22;
        const first: Vec3 = [Math.cos(course) * firstR, 0.01, Math.sin(course) * firstR];
        const size = settler.out ?? 1;
        let at: Vec3;
        if (onCase || p < 0.4) {
          const t = onCase ? smooth(0, 0.75, p) : smooth(0, 0.4, p);
          at = leap(homely, first, t, 0.55);
        } else if (p < 0.5) {
          const t = (p - 0.4) / 0.1;
          at = [
            Math.cos(course) * mix(firstR, brink, t),
            0.01,
            Math.sin(course) * mix(firstR, brink, t),
          ];
        } else {
          const from: Vec3 = [Math.cos(course) * brink, 0.01, Math.sin(course) * brink];
          const [x, z] = beside(course, mix(0.3, lane as number, smooth(0.72, 1, p)));
          at = leap(from, [x, TABLE, z], smooth(0.5, 0.74, p), 0.3);
        }

        const flown = settler.flying ? clamp(p / left.progress) : 1;
        if (settler.flying) at = leap(DRAIN, left.at, smooth(0, 1, flown), 1.2 * left.progress);
        else settler.left = { at, progress: p };

        // Faces the way it marches: along the lane, or straight out while it leaves
        const [ax, az] = beside(course + 0.04, 0.6);
        const [bx, bz] = beside(course - 0.04, 0.6);
        const ahead = Math.atan2(bx - ax, bz - az);
        const outwards = Math.atan2(Math.cos(course), Math.sin(course));
        const leaving = turn(1, outwards);
        // and, like anyone on a stage, turns half to the audience
        const facing = between(leaving, between(turn(1, ahead), facingUs, 0.36), smooth(0.7, 1, p));
        const pose: Pose = {
          at,
          turned: between(stand, facing, smooth(0, 0.35, p)),
          scale: mix(home * radius, size, smooth(0, 0.55, p)) * smooth(0, 0.7, flown),
          inside: p < 0.12 && !settler.flying ? within : 0,
          pull: settler.flying ? Math.sin(Math.PI * flown) * 0.5 : 0,
          stride: stride * (0.75 / size + 0.25) + round,
          up: smooth(0.1, 0.4, p),
        };
        figure.draw(pose);
        if (settler.who === 'lighthouse') {
          const sweep = turn(1, angle * GEARS.sweep);
          decals.light(at, sweep, settler.flying ? 0 : smooth(0.7, 1, p));
        }
      }
    },
  };
}
