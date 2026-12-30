// Who lives on the planet, and the way each takes out of the screen, over the case and round the
// table. All of it follows from how far the crank has turned and how far the world is out

import type { meshPool } from '@typegpu/kit';
import { WRAP } from './bits.ts';
import { CASE, TABLE } from './device.ts';
import { createFigure, createShapes, type Figure, type FigureName } from './figures.ts';
import {
  addPart,
  between,
  clamp,
  mix,
  rotated,
  smooth,
  times,
  turn,
  type Bits,
  type Part,
  type Pose,
  type Quat,
} from './rig.ts';
import { loft, outline, turned, type Vec3 } from './shapes.ts';
import { createPlanet, ground, isWood } from './planet.ts';

const TAU = Math.PI * 2;
/** Radians the planet rolls, strides walked and radians marched per radian of the crank. */
const GEARS = { roll: 0.42, stride: 0.3, march: 0.085 };
/** The planet in the screen and out of it: its radius, and its middle's height once out. */
const PLANET = { small: 0.76, large: 1.1, height: 0.24, depth: 1.05 };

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
  { who: 'lighthouse', round: 0.62, along: -0.18, home: 0.85, out: 1.7, at: 3.75, dares: 0.4, lane: 0.72 },
  { who: 'keeper', round: 0.95, along: 0.35, home: 0.52, out: 1.0, at: 4.35, dares: 0.55, lane: 0.72 },
  { who: 'house', round: 0.2, along: 0.42, home: 0.62, out: 1.15, at: 2.75, dares: 0.6, lane: 0.8 },
  { who: 'house', round: 3.3, along: -0.3, home: 0.55, out: 1.05, at: 1.2, dares: 0.65, lane: 0.7 },
  { who: 'sheep', round: 1.15, along: -0.42, home: 0.42, out: 0.66, at: 2.5, dares: 0.3, lane: 'case' },
  { who: 'sheep', round: 0.35, along: 0.1, home: 0.42, out: 0.64, at: 3.1, dares: 0.35, lane: 'case' },
  { who: 'sheep', round: -0.4, along: -0.35, home: 0.42, out: 0.86, at: 2.2, dares: 0.5, lane: 0.55 },
  { who: 'sheep', round: 1.7, along: 0.15, home: 0.42, out: 0.84, at: 5.6, dares: 0.6, lane: 0.6 },
  { who: 'sheep', round: 2.4, along: 0.4, home: 0.42, out: 0.86, at: 0.5, dares: 0.5, lane: 0.6, late: 0.42 },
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

const edge = outline(CASE, 0.16);
const rim = outline(CASE, 0);

/** A point round the case, `out` beyond its edge. */
const beside = (angle: number, out: number): [x: number, z: number] => {
  const r = rim(-angle) + out;
  return [Math.cos(angle) * r, Math.sin(angle) * r];
};

const leap = (a: Vec3, b: Vec3, t: number, height: number): Vec3 => [
  mix(a[0], b[0], t),
  mix(a[1], b[1], t) + Math.sin(Math.PI * t) * height,
  mix(a[2], b[2], t),
];

export interface Moment {
  readonly dt: number;
  /** Radians the crank has turned, as its ratchet shows it. */
  readonly turned: number;
  /** How far the world wants out, from 0 to 1. */
  readonly out: number;
  readonly unwinding: boolean;
  /** The unit direction the eye looks in, through the screen's middle. */
  readonly looking: Vec3;
}

export function createParade(bits: Bits, pool: meshPool.MeshPool) {
  const shapes = createShapes(pool);
  const planet = createPlanet(bits, pool);

  const settlers = SETTLERS.map((settler) => ({
    ...settler,
    figure: createFigure(bits, shapes, settler.who),
    progress: 0,
    waited: 0,
    /** Where it stood when the screen called it back, and how far out that was. */
    left: { at: [0, 0, 0] as Vec3, progress: 1 },
  }));

  const whale = { figure: createFigure(bits, shapes, 'whale'), progress: 0.36, above: true };
  const cloud: { figure: Figure; progress: number } = {
    figure: createFigure(bits, shapes, 'cloud'),
    progress: 0,
  };
  const rain = Array.from({ length: 14 }, () =>
    addPart(bits, shapes.drop, { size: [0.022, 0.13, 0.022], wrap: WRAP.round, tone: 0 }),
  );

  const hoop = pool.add(
    loft(
      turned(56, [
        Array.from({ length: 13 }, (_, k): [number, number] => {
          const angle = -Math.PI / 2 + (k / 12) * TAU;
          return [1 + 0.07 * Math.cos(angle), 0.05 * Math.sin(angle)];
        }),
      ]),
      { outlined: true },
    ),
  );
  const ripples = Array.from({ length: 6 }, () => ({
    part: addPart(bits, hoop, { size: 1, wrap: WRAP.flat, tone: 1 }) as Part,
    at: [0, 0, 0] as Vec3,
    age: 9,
    wide: 1,
  }));
  const spray = Array.from({ length: 26 }, (_, k) => ({
    part: addPart(bits, shapes.ball, { size: 0.03 + (k % 4) * 0.014, wrap: WRAP.round, tone: 1 }),
    at: [0, 0, 0] as Vec3,
    age: 9,
    turn: k * 2.4,
    push: 0.7 + ((k * 7) % 10) / 10,
  }));
  let nextRipple = 0;

  let risen = 0.5;
  let climbing = 0;

  /** Throws up a splash and rings on the table. */
  const splash = (x: number, z: number, size: number) => {
    for (const wide of [1, 0.55]) {
      const ripple = ripples[nextRipple++ % ripples.length]!;
      ripple.at = [x, TABLE, z];
      ripple.age = 0;
      ripple.wide = wide * size;
    }
    for (const drop of spray) {
      drop.at = [x, TABLE, z];
      drop.age = 0;
    }
  };

  return {
    /** How far the planet is out of the screen, from 0 to 1. */
    get risen() {
      return risen;
    },

    update({ dt, turned: angle, out, unwinding, looking }: Moment) {
      // The planet springs out past its size and settles, and drops back faster
      climbing += ((out - risen) * (unwinding ? 90 : 42) - climbing * (unwinding ? 17 : 9)) * dt;
      risen = clamp(risen + climbing * dt, 0, 1.12);
      const radius = mix(PLANET.small, PLANET.large, risen);
      // In, it hangs on the line of sight, so it rises straight at the eye and stays centred
      const deep = PLANET.depth / Math.max(-looking[1], 0.2);
      const middle: Vec3 = [
        looking[0] * deep * (1 - risen),
        mix(looking[1] * deep, PLANET.height, risen),
        looking[2] * deep * (1 - risen),
      ];
      const roll = angle * GEARS.roll;
      const spun = turn(0, roll);
      const within = risen < 0.22 ? 2 : 1;
      planet.draw({
        at: middle,
        turned: spun,
        scale: radius,
        inside: within,
        pull: 0,
        stride: 0,
        up: 0,
      });

      const facingUs = turn(1, Math.atan2(-looking[0], -looking[2]));
      const stride = angle * GEARS.stride;
      const march = angle * GEARS.march;

      for (const settler of settlers) {
        const { round, along, home, figure } = settler;
        const stand = times(turn(0, roll + round), turn(2, -Math.asin(along)));
        const up = rotated(stand, [0, 1, 0]);
        const high = radius * ground(round, along);
        const homely: Vec3 = [
          middle[0] + up[0] * high,
          middle[1] + up[1] * high,
          middle[2] + up[2] * high,
        ];
        const lane = settler.lane;
        let flying = false;
        const goes = settler.dares !== undefined && out > settler.dares && !unwinding;
        if (goes) {
          settler.progress = Math.min(settler.progress + dt / 1.7, 1);
          settler.waited = 0;
        } else if (out < 0.5 || unwinding) {
          settler.waited += dt;
          // It runs backwards with the crank first, then flies
          if (settler.waited > (settler.late ?? (settler.along + 0.5) * 0.35)) {
            settler.progress = Math.max(settler.progress - dt / 0.62, 0);
            flying = true;
          }
        }
        const p = settler.progress;
        const { left } = settler;
        if (p <= 0 || lane === undefined || settler.at === undefined) {
          figure.draw({
            at: homely,
            turned: times(stand, turn(1, along * 3)),
            scale: home * radius,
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

        if (flying) {
          const t = clamp(p / left.progress);
          at = leap(homely, left.at, smooth(0, 1, t), 1.1 * left.progress);
        } else {
          settler.left = { at, progress: p };
        }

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
          scale: mix(home * radius, size, smooth(0, 0.55, p)),
          inside: p < 0.12 ? within : 0,
          pull: flying ? Math.sin(Math.PI * clamp(p / left.progress)) * 0.5 : 0,
          stride: stride * (0.75 / size + 0.25) + round,
          up: smooth(0.1, 0.4, p),
        };
        figure.draw(pose);
      }

      // The whale: one great leap over the bezel, then it swims through the table
      if (out > 0.2 && !unwinding) whale.progress = Math.min(whale.progress + dt / 1.5, 1);
      else if (unwinding || out < 0.2) whale.progress = Math.max(whale.progress - dt / 0.9, 0);
      const w = whale.progress;
      const way = 1.9 - angle * 0.11;
      const wave = (t: number) => Math.sin(t * 3.1 - 0.4);
      const swim = (t: number): Vec3 => {
        const [x, z] = beside(t, 1.95);
        const lift = wave(t);
        return [x, TABLE + (lift > 0 ? lift * 1.15 : lift * 1.0) - 0.12, z];
      };
      const den: Vec3 = [middle[0], middle[1] + radius * 0.55, middle[2] + radius * 0.6];
      const from = swim(way + 0.02);
      const to = swim(way - 0.02);
      const t = smooth(0, 1, w);
      const at = leap(den, swim(way), t, 1.5);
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
      whale.figure.draw({
        at,
        turned: between(diving, swimming, smooth(0.75, 1, w)),
        scale: mix(0.16, 1.22, smooth(0, 0.7, w)) * (w > 0 ? 1 : 0),
        inside: w < 0.14 ? within : 0,
        pull: unwinding ? Math.sin(Math.PI * w) * 0.5 : 0,
        stride: stride * 0.45,
        up: 1,
      });
      const above = at[1] > TABLE;
      if (above !== whale.above && w > 0.6 && !unwinding) splash(at[0], at[2], 1);
      whale.above = above;

      // A cloud that hangs over the case and rains on it
      if (out > 0.45 && !unwinding) cloud.progress = Math.min(cloud.progress + dt / 1.6, 1);
      else if (unwinding || out < 0.3) cloud.progress = Math.max(cloud.progress - dt / 0.8, 0);
      const c = smooth(0, 1, cloud.progress);
      const drift = 4.35 - angle * 0.02;
      const sky: Vec3 = [Math.cos(drift) * 1.5, 1.35, Math.sin(drift) * 1.25 + 0.2];
      const low: Vec3 = [middle[0] - radius * 0.4, middle[1] + radius * 1.02, middle[2] + radius * 0.35];
      const cloudAt = leap(low, sky, c, 0.4);
      const cloudSize = mix(radius * 0.5, 1.25, c);
      const upright: Quat = turn(1, -0.4);
      cloud.figure.draw({
        at: cloudAt,
        turned: upright,
        scale: cloudSize,
        inside: c < 0.2 ? within : 0,
        pull: unwinding ? Math.sin(Math.PI * c) * 0.5 : 0,
        stride: 0,
        up: 0,
      });
      rain.forEach((drop, k) => {
        const fall = (((angle * 0.16 + k * 0.618) % 1) + 1) % 1;
        const x = cloudAt[0] + Math.cos(k * 2.4) * 0.34 * Math.sqrt((k + 1) / 14) * cloudSize;
        const z = cloudAt[2] + Math.sin(k * 2.4) * 0.2 * cloudSize;
        const inCase = Math.hypot(x, z) < rim(-Math.atan2(z, x));
        const floor = inCase ? 0 : TABLE;
        drop.put(
          {
            at: [x, mix(cloudAt[1] - 0.2, floor, fall), z],
            turned: [0, 0, 0, 1],
            scale: 1,
            inside: 0,
            pull: 0,
            stride: 0,
            up: 0,
          },
          [0, 0, 0],
          undefined,
          smooth(0.8, 1, c),
        );
      });

      const still = { turned: [0, 0, 0, 1] as Quat, inside: 0, stride: 0, up: 0, pull: 0 };
      for (const ripple of ripples) {
        ripple.age += dt * (unwinding ? 2 : 1);
        const shown = ripple.age < 1.1;
        const r = shown ? (0.4 + 1.0 * (1 - Math.exp(-ripple.age * 2.2))) * ripple.wide : 0;
        const [x, y, z] = ripple.at;
        ripple.part.put({ ...still, at: [x, y - ripple.age * 0.055, z], scale: r }, [0, 0, 0]);
      }
      for (const drop of spray) {
        drop.age += dt;
        const [x, y, z] = drop.at;
        const s = drop.age;
        const high2 = y + (2.6 + drop.push) * s - 5.2 * s * s;
        const r = 0.35 + s * drop.push;
        const shown = high2 > TABLE - 0.1 && s < 2 ? 1 : 0;
        drop.part.put(
          { ...still, at: [x + Math.cos(drop.turn) * r, high2, z + Math.sin(drop.turn) * r], scale: shown },
          [0, 0, 0],
        );
      }
    },
  };
}
