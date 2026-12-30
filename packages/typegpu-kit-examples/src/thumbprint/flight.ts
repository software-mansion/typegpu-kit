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
/** The least the view tips down, so the glass's horizon stays out of it. */
const LOWEST = 0.31;
/** The flight, by seconds since the press. */
const FLIGHT: readonly (Shot & { readonly time: number })[] = [
  { time: 2.05, at: [0.35, 2.55], distance: 2.35, yaw: 0.55, pitch: 0.32 },
  { time: 3.4, at: [-0.2, 1.35], distance: 2.9, yaw: 0.12, pitch: 0.45 },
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

/** The flight at `time`: a curve through its shots that keeps its speed as it passes one. */
function flown(time: number): Shot {
  let i = 0;
  while (i < FLIGHT.length - 2 && time > FLIGHT[i + 1]!.time) i++;
  const pick = (k: number) => FLIGHT[Math.min(FLIGHT.length - 1, Math.max(0, k))]!;
  const [a, b, c, e] = [pick(i - 1), pick(i), pick(i + 1), pick(i + 2)] as const;
  const takes = c.time - b.time;
  const t = clamp((time - b.time) / takes);
  const join = (of: (shot: Shot) => number) => {
    const [from, to] = [of(b), of(c)];
    const leaves = ((to - of(a)) / (c.time - a.time)) * takes;
    const comes = ((of(e) - from) / (e.time - b.time)) * takes;
    const rest = 3 * (to - from) - 2 * leaves - comes;
    return from + t * (leaves + t * (rest + t * (2 * (from - to) + leaves + comes)));
  };
  return {
    at: [join((s) => s.at[0]), join((s) => s.at[1])],
    distance: join((s) => s.distance),
    yaw: join((s) => s.yaw),
    pitch: join((s) => s.pitch),
  };
}

export const DIVE = 2.05;
/** Seconds from the unlock until the climb starts, and that it takes. */
export const CLIMB = { after: 2.5, takes: 3.75 };

/** How far down the view still is `time` seconds into the climb: it stops over the core halfway. */
export const climb = (time: number) =>
  1 - 0.42 * smooth(time / 1.6) - 0.58 * smooth((time - 1.95) / (CLIMB.takes - 1.95));

/**
 * Writes the view `time` seconds into the flight, `dive` of the way down from the lock screen,
 * drawn `watched` of the way to the dam, with `lean` following the finger. The way `home` stops
 * straight above the core.
 */
export function fly(
  pose: cameras.Orbit,
  time: number,
  dive: number,
  watched: number,
  home: boolean,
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
  // Narrow windows stand further back and higher, to keep the canyons and the lighthouse in view
  const back = Math.max(1, 1.05 / Math.sqrt(aspect));
  const near = shot.distance * back;
  // The view turns towards the land before it falls, and falls evenly at every height
  pose.distance = Math.exp(lerp(Math.log(lock), Math.log(near), down));
  const level = home ? 0.56 : 0.15;
  // It has tipped before it lands, or its upper edge would cut off the lighthouse
  const tip = smooth((dive - level) / (home ? 1 - level : 0.72));
  pose.pitch = lerp(
    LOCK.pitch,
    Math.max(LOWEST, shot.pitch + (back - 1) * 0.3 * (1 - watched) + lean[1] * 0.12),
    tip,
  );
  pose.yaw = lerp(LOCK.yaw, shot.yaw / back ** 2 - lean[0] * 0.25, tip);
  // The target arrives early, so the fall ends where the eye already is
  const aim = 1 - (1 - down) * (pose.distance / lock) ** (home ? 1.6 : 0.25);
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
