import type { d } from 'typegpu';
import type { Shot } from './shot.ts';
import { YOLK } from './shot.ts';
import type { Moment } from './timer.ts';

const clamp01 = (x: number) => Math.min(1, Math.max(0, x));
const smooth = (a: number, b: number, x: number) => {
  const t = clamp01((x - a) / (b - a));
  return t * t * (3 - 2 * t);
};
const mix = (a: number, b: number, t: number) => a + (b - a) * t;

/** Out of sight, which the shaders skip. */
const AWAY = 99;

/** The camera's pose over cloud tops at dawn, and over the whole pan by noon. */
export function filming({ sun, cracking, lifting, heat }: Moment, aspect: number) {
  const day = Math.max(
    smooth(0.01, 0.3, sun),
    cracking < 0 ? 0 : 1 - smooth(1.6, 4.4, cracking),
    heat,
    lifting > 0 ? 1 : 0,
  );
  // A narrow screen steps back and widens until the pan fits
  const fov = aspect < 1.2 ? mix(1.15, 0.7, clamp01((aspect - 0.45) / 0.75)) : 0.7;
  const across = Math.tan(fov / 2) * aspect;
  const fit = Math.max(1, mix(0.36, aspect < 1 ? 0.45 : 0.56, day) / across);
  // It bows to the spatula, to see it come over the horizon
  const bow = smooth(0, 0.3, lifting) * 0.16;
  return { pitch: mix(0.23, 0.6, day) - bow, distance: mix(1.32, 2.75, day) * fit, fov };
}

/** The blade's middle and pitch over the lift: up behind the horizon, over the egg, at the eye. */
const LIFT = [
  { at: 0, pose: [0, -2.9, -4.6, 1.3] },
  { at: 0.45, pose: [0, -0.05, -3.9, 1.12] },
  { at: 0.78, pose: [0, 0.75, -1.1, 0.25] },
  { at: 1, pose: [0, 1.05, 1.2, 0.5] },
] as const;

function spatula(lifting: number): d.v4f | [number, number, number, number] {
  if (lifting <= 0) return [0, AWAY, 0, 0];
  let k = 1;
  while (k < LIFT.length - 1 && lifting > LIFT[k]!.at) k++;
  const from = LIFT[k - 1]!;
  const to = LIFT[k]!;
  const t = smooth(from.at, to.at, lifting);
  const [x, y, z, w] = [0, 1, 2, 3].map((i) => mix(from.pose[i]!, to.pose[i]!, t));
  return [x!, y!, z!, w!];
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
  const falls = smooth(OPENS, LANDS + 0.1, cracking) ** 1.6;
  const shells = cracking >= 0 && cracking < 1.8;
  const top = 0.27 * (1 - Math.exp(-(Math.max(sun, -0.05) + 0.12) / 0.15));
  const cooked = 0.45 + 0.55 * smooth(0, 0.35, sun);
  return {
    sun,
    lamp: top + 0.05,
    yolk: (cracking < 0 && whole < 1 ? mix(-0.02, top, whole) : top) - YOLK.half,
    spread: moment.gone ? 0 : moment.spread,
    crisp: crispness * cooked * moment.spread + venus * 1.1,
    film: mix(0.022, -0.08, smooth(-0.02, 0.09, sun)) * whole - (1 - whole) * 0.1,
    // It burns off as the day warms
    haze: haze * (mix(1.2, 0.4, smooth(0.08, 0.34, sun)) + venus * 3),
    whole: moment.gone ? 0 : whole,
    spatula: spatula(moment.lifting),
    shells: shells
      ? [0, 0.5 + 0.9 * (1 - smooth(0, 0.3, cracking)) + 1.4 * smooth(1, 1.8, cracking), 0, smooth(OPENS, 1, cracking)]
      : [0, AWAY, 0, 0],
    drop: cracking >= OPENS && cracking < LANDS + 0.1 ? [mix(0.5, 0.04, falls), 0.085] : [AWAY, 0],
    wound: moment.wound,
    heat: moment.heat,
    spit: moment.spit,
  };
}
