import type { d } from 'typegpu';
import { EGG, type Shot, YOLK } from './shot.ts';
import { type Moment, SUN } from './timer.ts';

const clamp01 = (x: number) => Math.min(1, Math.max(0, x));
const smooth = (a: number, b: number, x: number) => {
  const t = clamp01((x - a) / (b - a));
  return t * t * (3 - 2 * t);
};
const mix = (a: number, b: number, t: number) => a + (b - a) * t;

/** Out of sight, which the shaders skip. */
const AWAY = 99;

/** The camera's pose over cloud tops at dawn, and over the whole pan by noon. */
export function filming({ sun, cracking, lifting, broken }: Moment, aspect: number) {
  const day = Math.max(
    smooth(0, 0.2, sun),
    cracking < 0 ? 0 : 1 - smooth(1.6, 4.4, cracking),
    lifting > 0 || broken ? 1 : 0,
  );
  // A narrow screen steps back and widens until the pan fits
  const fov = aspect < 1.2 ? mix(1.15, 0.7, clamp01((aspect - 0.45) / 0.75)) : 0.7;
  const across = Math.tan(fov / 2) * aspect;
  const fit = Math.max(1, mix(0.36, aspect < 1 ? 0.38 : 0.56, day) / across);
  // It bows to the spatula, to see it come over the horizon
  const bow = smooth(0, 0.3, lifting) * 0.16;
  const over = aspect < 1 ? 0.14 * day : 0;
  return { pitch: mix(0.3, 0.6, day) + over - bow, distance: mix(1.32, 2.75, day) * fit, fov };
}

/** When the egg hops, as a share of the lift, and when it lies on the blade, this high in the pan. */
const HOPS = 0.44;
const UNDER = 0.58;
const CAUGHT = 0.22;
/** The blade's middle, pitch and size: up behind the horizon, under the egg, and home with it. */
const LIFT = [
  { at: 0, pose: [0, -3.4, -4.8, 1.2, 2.4] },
  { at: 0.27, pose: [0, 0.1, -4.2, 0.95, 2.2] },
  { at: 0.45, pose: [0, 0.62, -1.5, -0.35, 0.9] },
  { at: UNDER, pose: [0, CAUGHT, EGG.z, 0, 0.8] },
  { at: 0.74, pose: [0, 0.6, -0.5, -0.42, 0.8] },
  { at: 1, pose: [0, -4.4, -5.2, 1, 0.8] },
] as const;

/** Where the spatula is, and the egg, which hops to let the blade in under it. */
function lift(lifting: number): Pick<d.InferInput<typeof Shot>, 'spatula' | 'blade' | 'carried'> {
  if (lifting <= 0) return { spatula: [0, AWAY, 0, 0], blade: 1, carried: [0, 0, 0, 0] };
  let k = 1;
  while (k < LIFT.length - 1 && lifting > LIFT[k]!.at) k++;
  const from = LIFT[k - 1]!;
  const to = LIFT[k]!;
  const t = smooth(from.at, to.at, lifting);
  const [x, y, z, w, blade] = [0, 1, 2, 3, 4].map((i) => mix(from.pose[i]!, to.pose[i]!, t));
  const hop = clamp01((lifting - HOPS) / (UNDER - HOPS));
  const up = Math.sin(Math.PI * hop);
  return {
    spatula: [x!, y!, z!, w!],
    blade: blade!,
    carried:
      lifting > UNDER
        ? [x!, y!, z! - EGG.z, w!]
        : [0, CAUGHT * hop + 0.4 * up, 0, -0.18 * up],
  };
}

/** Seconds after the shells come that they open, and that the egg lands. */
const OPENS = 0.35;
const LANDS = 0.75;

/** What the shaders read of a moment, but for the time and the camera's tilt. */
export function posing(
  moment: Moment,
  { haze, crispness }: { haze: number; crispness: number },
): Omit<d.InferInput<typeof Shot>, 'time' | 'tilt'> {
  const { sun, cracking, whole, venus } = moment;
  const falls = smooth(OPENS, LANDS, cracking) ** 1.6;
  const shells = cracking >= 0 && cracking < 1.8;
  // On the spatula the sun sets, and the yolk stays up
  const rise = mix(sun, Math.max(sun, SUN.medium), smooth(0, 0.12, moment.lifting));
  // A sliver behind the clouds at first, and clear of them all by morning
  const top = mix(0.066, 0.24, smooth(-0.015, 0.1, rise));
  const cooked = 0.45 + 0.55 * smooth(0, 0.35, rise);
  return {
    sun,
    lamp: top + 0.05,
    yolk: mix(-0.02, top, moment.gone ? 1 : whole) - YOLK.half,
    spread: moment.gone ? 0 : moment.spread,
    crisp: crispness * cooked * moment.spread + venus * 1.1,
    film: mix(0.022, -0.08, smooth(-0.035, 0.018, rise)) * whole - (1 - whole) * 0.1,
    // It burns off as the day warms
    haze: haze * (mix(1.2, 0.4, smooth(0.08, 0.34, sun)) + venus * 1.5),
    whole: moment.gone ? 0 : whole,
    ...lift(moment.lifting),
    shells: shells
      ? [
          0,
          0.5 + 0.9 * (1 - smooth(0, 0.3, cracking)) + 1.4 * smooth(1, 1.8, cracking),
          0,
          smooth(OPENS, 1, cracking),
        ]
      : [0, AWAY, 0, 0],
    drop: cracking >= OPENS && cracking < LANDS ? [mix(0.5, 0.04, falls), 0.085] : [AWAY, 0],
    wound: moment.wound,
    heat: moment.heat,
    venus,
    spit: moment.spit,
  };
}
