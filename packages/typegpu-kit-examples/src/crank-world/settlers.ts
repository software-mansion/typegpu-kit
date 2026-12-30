// Who lives on the planet and walks out of it: the lighthouse, its keeper, the houses and the sheep

import { createFigure, type FigureName } from './figures.ts';
import type { Decals } from './decals.ts';
import { BUTTON, BUTTONS, TABLE } from './device.ts';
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
  type Quat,
} from './rig.ts';
import type { Vec3 } from './shapes.ts';
import { beside, edge, GEARS, leap, type World } from './ways.ts';

const TAU = Math.PI * 2;
/** The lamp's height in the lighthouse's own size. */
const LAMP = 1.12;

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
  /** Seconds it waits once the world wants out, and before it flies back. */
  readonly waits?: number;
  readonly late?: number;
  /** How fast it marches, 1 by default. */
  readonly pace?: number;
  /** The lane it walks: on the case, or a table lane's distance from the case. */
  readonly lane?: 'case' | number;
}

/** How far out the world must be before anyone dares, and the least that keeps them out. */
const DARES = { go: 0.35, stay: 0.2 };
/** Strides per radian marched, for a figure of size 1: about what its legs cover on the table. */
const STEPS = 5;
/** Where the last sheep gets out, so that the show stops it on the large button. */
const LAST = 4.5;
/** Seconds the way out takes, and the way back. */
const WAY = { out: 1.7, back: 0.62, yanked: 0.36 };
/** The hero's step over the bezel: the shares of its way out in which it stands astride. */
const ASTRIDE = { from: 0.24, to: 0.42 };

const SETTLERS: readonly Settler[] = [
  {
    who: 'lighthouse',
    round: -0.7,
    along: -0.2,
    home: 0.72,
    out: 1.75,
    at: 1.88,
    waits: 0.7,
    lane: 0.72,
    pace: 0.6,
  },
  {
    who: 'keeper',
    round: -0.3,
    along: 0.05,
    home: 0.6,
    out: 1.05,
    at: 2.45,
    waits: 1.1,
    lane: 0.72,
    pace: 0.6,
  },
  {
    who: 'house',
    round: 0.65,
    along: 0.35,
    home: 0.62,
    out: 1.15,
    at: 3.5,
    waits: 1.25,
    lane: 0.8,
    pace: 0.6,
  },
  {
    who: 'house',
    round: 0.1,
    along: -0.5,
    home: 0.55,
    out: 1.05,
    at: 4.7,
    waits: 1.35,
    lane: 0.72,
    pace: 0.6,
  },
  {
    who: 'sheep',
    round: 0.2,
    along: -0.2,
    home: 0.42,
    out: 0.66,
    at: 2.75,
    waits: 1,
    lane: 'case',
    pace: 1.5,
  },
  {
    who: 'sheep',
    round: 0.9,
    along: 0.05,
    home: 0.42,
    out: 0.92,
    at: LAST,
    waits: 1.05,
    lane: 'case',
    pace: 1.5,
    late: 1.15,
  },
  {
    who: 'sheep',
    round: 0.55,
    along: 0.0,
    home: 0.42,
    out: 0.86,
    at: 3.0,
    waits: 1.15,
    lane: 0.6,
    pace: 0.6,
  },
  {
    who: 'sheep',
    round: 1.05,
    along: 0.5,
    home: 0.42,
    out: 0.84,
    at: 1.0,
    waits: 1.25,
    lane: 0.6,
    pace: 0.6,
  },
  { who: 'house', round: 2.3, along: 0.1, home: 0.44 },
  { who: 'house', round: 1.55, along: -0.1, home: 0.4 },
  { who: 'house', round: 2.75, along: -0.42, home: 0.46 },
  ...Array.from({ length: 230 }, (_, k) => ({
    who: 'pine' as const,
    round: (k * 2.399) % TAU,
    along: -0.8 + (1.6 * (k + 0.5)) / 230,
    home: 0.4 + ((k * 7) % 5) * 0.06,
  })).filter(({ round, along }) => isWood(round, along)),
];

/** How high the last sheep jumps, `alone` seconds after the others were called. */
const fright = (alone: number) => 0.42 * Math.sin(Math.PI * clamp((alone - 0.82) / 0.36)) ** 0.6;
/** Where it looks meanwhile: after the others, then at us. */
const glance = (alone: number) => -1.1 * (smooth(0.1, 0.25, alone) - smooth(0.5, 0.65, alone));

/** The hero's stride over the bezel: one boot down on the lid, the other held high above the rim. */
const stepping = (p: number) =>
  0.16 * smooth(ASTRIDE.from * 0.6, ASTRIDE.from, p) + 0.34 * smooth(ASTRIDE.to, 0.55, p);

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
    /** Where it stood when the screen called it back, how far out that was, and the crank then. */
    left: { at: [0, 0, 0] as Vec3, progress: 1, gone: 0 },
    /** How far off its way a flight turned back in the air has put it, which it walks off. */
    astray: [0, 0, 0] as Vec3,
  }));
  type Living = (typeof settlers)[number];
  let everyone = true;
  const steps = BUTTONS.map(() => 0);

  /** Moves it out or back, each in its own time. */
  const step = (settler: Living, { dt, gone, out, unwinding }: World) => {
    const { left, late, along, waits = 0 } = settler;
    if (settler.lane === undefined) return;
    const returns = unwinding || out < DARES.stay;
    if (returns !== settler.waited < 0) settler.waited = 0;
    // Counts up on the way out and down on the way back
    settler.waited += returns ? -dt : out > DARES.go || settler.progress > 0 ? dt : 0;
    if (returns) {
      if (settler.progress > 0 && -settler.waited > (late ?? (along + 0.5) * 0.3)) {
        settler.progress = Math.max(settler.progress - dt / (late ? WAY.yanked : WAY.back), 0);
        settler.flying = true;
        settler.back = 0;
      }
    } else if (settler.waited > waits || settler.progress > 0) {
      settler.progress = Math.min(settler.progress + dt / WAY.out, 1);
      if (settler.flying && settler.progress >= left.progress) settler.flying = false;
    }
    if (!returns) left.gone = gone;
    const fade = Math.exp(-dt * 2.5);
    const [x, y, z] = settler.astray;
    settler.astray = [x * fade, y * fade, z * fade];
  };

  /** Its place on the way from `homely` to its lane, `p` of the way out. */
  const wayOut = (settler: Living, homely: Vec3, course: number, p: number): Vec3 => {
    const brink = edge(-course);
    const round = (r: number, y: number): Vec3 => [Math.cos(course) * r, y, Math.sin(course) * r];
    if (settler.lane === 'case') {
      return leap(homely, round((1.2 + brink) / 2, 0.01), smooth(0, 0.75, p), 0.55);
    }
    if (settler.who === 'lighthouse') {
      const { from, to } = ASTRIDE;
      const bezel = round(1.27, 0.01);
      if (p < to) return leap(homely, bezel, smooth(0, from, p), 0.6);
      if (p < 0.55) return leap(bezel, round(brink - 0.1, 0.01), smooth(to, 0.55, p), 0.08);
    } else if (p < 0.4) {
      return leap(homely, round(1.22, 0.01), smooth(0, 0.4, p), 0.55);
    } else if (p < 0.55) {
      return round(mix(1.22, brink - 0.1, smooth(0.4, 0.55, p)), 0.01);
    }
    const [x, z] = beside(course, mix(0.3, settler.lane ?? 0, smooth(0.75, 1, p)));
    return leap(round(brink - 0.1, 0.01), [x, TABLE, z], smooth(0.55, 0.78, p), 0.35);
  };

  /** Steps on the buttons in its way, and returns how high it stands on them. */
  const overButtons = (settler: Living, [x, , z]: Vec3, p: number, jump: number) => {
    if (settler.lane !== 'case') return 0;
    let high = 0;
    BUTTONS.forEach((button, k) => {
      const near =
        1 - smooth(button.r * 0.8, button.r + 0.16, Math.hypot(x - button.x, z - button.z));
      const on = near * smooth(0.5, 0.75, p);
      steps[k] = Math.max(steps[k]!, on * (1 - smooth(0, 0.12, jump)));
      high = Math.max(high, on * (BUTTON.high - BUTTON.travel));
    });
    return high;
  };

  /** The turn along its lane at `course`, half towards the audience like anyone on a stage. */
  const marching = (settler: Living, course: number, facingUs: Quat) => {
    const out = settler.lane === 'case' ? -0.5 : (settler.lane ?? 0);
    const [ax, az] = beside(course - 0.04, out);
    const [bx, bz] = beside(course + 0.04, out);
    return between(turn(1, Math.atan2(ax - bx, az - bz)), facingUs, 0.36);
  };

  return {
    /** Whether everyone is in the screen. */
    get home() {
      return everyone;
    },

    /** How far each of the lid's buttons is stepped on, from 0 to 1. */
    get steps(): readonly number[] {
      return steps;
    },

    update(world: World) {
      const { gone, unwinding, middle, radius, spun, within, facingUs } = world;
      everyone = true;
      steps.fill(0);
      for (const settler of settlers) {
        const { round, along, home, figure, left } = settler;
        step(settler, world);
        const stand = times(spun, settler.base);
        const up = rotated(stand, [0, 1, 0]);
        const high = radius * settler.high;
        const homely: Vec3 = [
          middle[0] + up[0] * high,
          middle[1] + up[1] * high,
          middle[2] + up[2] * high,
        ];
        const p = settler.progress;
        if (p <= 0 || settler.lane === undefined || settler.at === undefined) {
          settler.flying = false;
          settler.back = Math.min(settler.back + world.dt * 4, 1);
          figure.draw({
            at: homely,
            turned: times(stand, turn(1, along * 3)),
            scale: home * radius * settler.back,
            inside: within,
            pull: 0,
            stride: gone * GEARS.stride,
            up: 0,
          });
          if (settler.who === 'lighthouse') decals.light(homely, spun, 0);
          continue;
        }
        everyone = false;

        // One that dawdles digs its heels in. The others run backwards with the crank
        const halted = settler.late !== undefined && (unwinding || settler.waited < 0);
        const turned = halted ? left.gone : gone;
        const course = settler.at - turned * GEARS.march * (settler.pace ?? 1);
        const size = settler.out ?? 1;
        const hero = settler.who === 'lighthouse';
        let at = wayOut(settler, homely, course, p);
        // How long it has stood there on its own. It looks about, then jumps with fright
        const alone = halted ? -settler.waited : 0;
        const flown = settler.flying ? clamp(p / left.progress) : 1;
        if (settler.flying) {
          // High enough to clear the case from the table
          const lob = settler.lane === 'case' ? 0.5 : 2.1;
          const ends = leap(DRAIN, left.at, smooth(0, 1, flown), lob * left.progress);
          settler.astray = [ends[0] - at[0], ends[1] - at[1], ends[2] - at[2]];
          at = ends;
        } else {
          const [x, y, z] = settler.astray;
          const jump = alone > 0 ? fright(alone) : 0;
          at = [at[0] + x, at[1] + y + overButtons(settler, at, p, jump) + jump, at[2] + z];
          left.at = at;
          left.progress = p;
        }

        const leaving = turn(1, Math.atan2(Math.cos(course), Math.sin(course)));
        const onwards = halted
          ? times(facingUs, turn(1, 0.3))
          : marching(settler, course, facingUs);
        const facing = between(leaving, onwards, smooth(0.7, 1, p));
        const upright = hero ? ASTRIDE.from : 0.35;
        const walked = (turned * GEARS.march * (settler.pace ?? 1) * STEPS) / size + round;
        // Over the bezel it takes one great step, a boot out on the lid and a boot still in
        const striding = hero && p < 0.55;
        const pose: Pose = {
          at,
          turned: between(stand, facing, smooth(0, upright, p)),
          scale: mix(home * radius, size, smooth(0, upright * 1.3, p)) * smooth(0, 0.7, flown),
          inside: p < 0.08 && !settler.flying ? within : 0,
          pull: settler.flying ? Math.sin(Math.PI * flown) * 0.5 : 0,
          stride: striding ? stepping(p) : walked,
          look: alone > 0 ? glance(alone) - 0.3 : 0,
          up: smooth(0.05, hero ? ASTRIDE.from : 0.4, p) * (striding ? 1.25 : 1),
        };
        figure.draw(pose);
        if (hero) {
          const lamp: Vec3 = [at[0], at[1] + LAMP * pose.scale, at[2]];
          // It comes down on the table, or on what stands in the way
          const sweep = times(turn(1, gone * GEARS.sweep), turn(0, 0.38));
          decals.light(lamp, sweep, settler.flying ? 0 : smooth(0.6, 0.9, p));
        }
      }
    },
  };
}
