// The story of an unlock: the lock screen, the dive, the flight up the flood and the climb home

import type { cameras } from '@typegpu/kit';
import { d } from 'typegpu';

/** A view of the land: where it looks, from how far, and how it banks. */
interface Shot {
  readonly at: readonly [x: number, z: number];
  readonly distance: number;
  readonly yaw: number;
  readonly pitch: number;
  /** The height it looks at, under the glass by default. */
  readonly height?: number;
}

/** Straight down on the lock screen. */
const LOCK = { at: [0, -0.95], yaw: 0, pitch: 1.5707 } as const;
/** What the lock screen shows, in world units, and what a narrow window must keep. */
const SCREEN = { height: 14.6, width: 8.6 };
/** The flight, by seconds since the press. */
const FLIGHT: readonly (Shot & { readonly time: number })[] = [
  { time: 2.05, at: [0.35, 2.55], distance: 2.35, yaw: 0.62, pitch: 0.4 },
  { time: 3.6, at: [-0.3, 1.25], distance: 3, yaw: 0.1, pitch: 0.56 },
  { time: 5.2, at: [0, 0.2], distance: 3.5, yaw: -0.3, pitch: 0.72 },
  { time: 7.5, at: [0, -0.3], distance: 3.1, yaw: -0.5, pitch: 0.66 },
  { time: 14, at: [0, -0.35], distance: 3.4, yaw: -1.2, pitch: 0.62 },
];

/** Low over the flood before the dam, with the lighthouse behind it. */
const CLOSE = { at: [0.1, -0.02], distance: 2.25, yaw: 0.55, pitch: 0.5, height: 0.02 };

const clamp = (x: number) => Math.min(1, Math.max(0, x));
const smooth = (x: number) => clamp(x) ** 2 * (3 - 2 * clamp(x));
const smoother = (x: number) => {
  const t = clamp(x);
  return t * t * t * (t * (t * 6 - 15) + 10);
};
const lerp = (a: number, b: number, t: number) => a + (b - a) * t;

/** Joins four numbers a second apart in a curve that passes through them. */
const through = (a: number, b: number, c: number, e: number, t: number) =>
  b + 0.5 * t * (c - a + t * (2 * a - 5 * b + 4 * c - e + t * (3 * (b - c) + e - a)));

function flown(time: number): Shot {
  let i = 0;
  while (i < FLIGHT.length - 2 && time > FLIGHT[i + 1]!.time) i++;
  const pick = (k: number) => FLIGHT[Math.min(FLIGHT.length - 1, Math.max(0, k))]!;
  const shots = [pick(i - 1), pick(i), pick(i + 1), pick(i + 2)] as const;
  const t = clamp((time - shots[1].time) / (shots[2].time - shots[1].time));
  const join = (of: (shot: Shot) => number) =>
    through(of(shots[0]), of(shots[1]), of(shots[2]), of(shots[3]), t);
  return {
    at: [join((s) => s.at[0]), join((s) => s.at[1])],
    distance: join((s) => s.distance),
    yaw: join((s) => s.yaw),
    pitch: join((s) => s.pitch),
  };
}

export const DIVE = 2.05;
/** Seconds from the unlock until the climb starts, and that it takes. */
export const CLIMB = { after: 2.7, takes: 2.5 };

/**
 * Writes the view `time` seconds into the flight, `dive` of the way down from the lock screen,
 * drawn `watched` of the way to the dam, with `lean` following the finger.
 */
export function fly(
  pose: cameras.Orbit,
  time: number,
  dive: number,
  watched: number,
  aspect: number,
  lean: readonly [number, number],
) {
  const flight = flown(time);
  const close = (from: number, to: number) => lerp(from, to, watched);
  const shot: Shot = {
    at: [close(flight.at[0], CLOSE.at[0]), close(flight.at[1], CLOSE.at[1])],
    distance: close(flight.distance, CLOSE.distance),
    yaw: close(flight.yaw, CLOSE.yaw),
    pitch: close(flight.pitch, CLOSE.pitch),
  };
  const down = smoother(dive);
  const fov = 0.62;
  const wide = Math.max(SCREEN.height, SCREEN.width / aspect);
  const lock = wide / 2 / Math.tan(fov / 2);
  // Narrow windows stand further back, to keep the canyons in view
  const near = shot.distance * Math.max(1, 1.05 / Math.sqrt(aspect));
  // The view turns towards the land before it falls, and falls evenly at every height
  pose.distance = Math.exp(lerp(Math.log(lock), Math.log(near), down));
  const tip = smooth((dive - 0.15) / 0.85);
  pose.pitch = lerp(LOCK.pitch, shot.pitch + lean[1] * 0.12, tip);
  pose.yaw = lerp(LOCK.yaw, shot.yaw - lean[0] * 0.25, tip);
  // The target arrives early, so the fall ends where the eye already is
  const aim = 1 - (1 - down) * (pose.distance / lock) ** 0.25;
  pose.target[0] = lerp(LOCK.at[0], shot.at[0], aim);
  pose.target[1] = lerp(-0.12, CLOSE.height, watched) * tip;
  pose.target[2] = lerp(LOCK.at[1], shot.at[1], aim);
  pose.fov = fov;
}

/** The shadow of the aeroplane, `time` seconds into the flight: its place and heading. */
export function planeAt(time: number) {
  const t = (time - 1.5) / 3;
  if (t < 0 || t > 1) return d.vec4f();
  return d.vec4f(lerp(2.3, -2, t), lerp(3.4, 0.9, t), -0.864, -0.503);
}
export { clamp, lerp, smooth };
