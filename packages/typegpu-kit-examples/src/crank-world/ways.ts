// What everyone on the planet moves by: the crank's gears, the ways round the case, and the moment

import { CASE } from './device.ts';
import { mix, smooth, type Quat } from './rig.ts';
import { outline, type Vec3 } from './shapes.ts';

const TAU = Math.PI * 2;

/**
 * Radians the planet rolls, strides walked and radians marched per radian of the crank. The show
 * gains five turns of the crank, which roll the planet twice round.
 */
export const GEARS = { roll: 0.4, stride: 0.3, march: 0.055, sweep: 0.3 };

/** Looks up an outline's radius at an angle, measured once. */
const measured = (radius: (angle: number) => number) => {
  const steps = 512;
  const radii = Array.from({ length: steps }, (_, k) => radius((k / steps) * TAU));
  return (angle: number) => {
    const at = (((angle / TAU) % 1) + 1) * steps;
    const k = Math.floor(at);
    return mix(radii[k % steps]!, radii[(k + 1) % steps]!, at - k);
  };
};

/** The lid's flat part and the case's edge, as radii at an angle. */
export const edge = measured(outline(CASE, 0.16));
export const rim = measured(outline(CASE, 0));

/** How much wider a way runs where the crank and the hand on it swing, at angle 0. */
const clearing = (angle: number) => {
  const away = Math.abs(angle - TAU * Math.round(angle / TAU));
  return 1.15 * (1 - smooth(0.5, 1, away));
};

/** A point round the case, `out` beyond its edge and clear of the crank. */
export const beside = (angle: number, out: number): [x: number, z: number] => {
  const r = rim(-angle) + out + clearing(angle);
  return [Math.cos(angle) * r, Math.sin(angle) * r];
};

/** A point `t` of the way along a leap from `a` to `b`. */
export const leap = (a: Vec3, b: Vec3, t: number, height: number): Vec3 => [
  mix(a[0], b[0], t),
  mix(a[1], b[1], t) + Math.sin(Math.PI * t) * height,
  mix(a[2], b[2], t),
];

/** One frame of the world. */
export interface World {
  readonly dt: number;
  /** Radians the crank has turned, as its ratchet shows it. */
  readonly angle: number;
  /** Radians it has turned since everyone was last at home, by which they all move. */
  readonly gone: number;
  /** How far the world wants out, from 0 to 1, and whether the crank's spring takes it back. */
  readonly out: number;
  readonly unwinding: boolean;
  /** The planet's middle, radius and turn. */
  readonly middle: Vec3;
  readonly radius: number;
  readonly spun: Quat;
  /** What a pose is `inside` while its figure is at home. */
  readonly within: number;
  /** The turn that faces the eye. */
  readonly facingUs: Quat;
}

/** Moves a progress from 0 to 1 towards one end, a whole way in `there` or `back` seconds. */
export const onward = (progress: number, dt: number, there: number, back: number, goes: boolean) =>
  goes ? Math.min(progress + dt / there, 1) : Math.max(progress - dt / back, 0);
