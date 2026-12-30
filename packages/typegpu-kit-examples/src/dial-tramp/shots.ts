// The idle loop's camera: close on a flying ball, low beside its landing, over the keypad, and wide

import { RADIUS } from './balls.ts';
import type { Point } from './flock.ts';
import { CALL, type Layout } from './layout.ts';
import { BACK, CROWD, LANDINGS, LEAVES, LOOP, mix, NUMBERS, smooth, THROW } from './story.ts';

export interface Shot {
  readonly target: Point;
  readonly distance: number;
  readonly pitch: number;
  readonly yaw: number;
  /** What is in focus, if not the target. */
  readonly focus?: Point | undefined;
}

/** Half of gravity: a flight of `t` seconds rises this times a quarter of `t` squared. */
const RISE = 19;
/** How deep the waiting ball is held, at first and at the moment it is let go. */
export const DEEP = { from: -0.84, to: -1.04 };
/** How far the camera stands from the waiting ball, from one at the lens, and from a landing. */
const AWAY = { waiting: 6.2, lens: 2.35, landing: 5 };
/** How it looks down on the ball: waiting, in flight, and low beside the landing. */
const PITCH = { waiting: 1.12, flight: 1.4, landing: 0.7 };
/** Shares of the whole view's distance, and how far the camera follows the dialling ball. */
const NEARER = {
  wide: { dialling: 0.66, follows: 0.6, crowd: 0.74 },
  tall: { dialling: 0.88, follows: 0.2, crowd: 0.88 },
} as const;

/** How deep the waiting ball sits at `time`, pushed a little further before the throw. */
export const depthAt = (time: number) =>
  time > THROW ? DEEP.from : mix(DEEP.from, DEEP.to, smooth(0, THROW, time));

const between = (a: Shot, b: Shot, t: number): Shot => ({
  target: [
    mix(a.target[0], b.target[0], t),
    mix(a.target[1], b.target[1], t),
    mix(a.target[2], b.target[2], t),
  ],
  distance: mix(a.distance, b.distance, t),
  pitch: mix(a.pitch, b.pitch, t),
  yaw: mix(a.yaw, b.yaw, t),
  focus: t > 0.5 ? b.focus : a.focus,
});

/** The shot at `time` of loop number `loop`, for a picture of an `aspect` that `whole` fits. */
export function shotAt(
  time: number,
  loop: number,
  layout: Layout,
  whole: Shot,
  aspect: number,
): Shot {
  const { keys } = layout;
  const five = keys[5]!;
  const call = keys[CALL]!;
  const near = NEARER[layout.name];
  // A narrow picture steps back until a key fits across it
  const back = Math.max(0.85 * Math.sqrt(1.3 / aspect), 1);

  // Close on the ball: waiting, flying to the lens at either end of the loop, and landing
  const ending = time > BACK.leaves;
  const [from, to] = ending ? [BACK.leaves, BACK.lands] : [LEAVES, LANDINGS[0]];
  const flight = to - from;
  const air = Math.min(Math.max(time - from, 0), flight);
  const lift = air * (flight - air) * RISE;
  const high = (4 * lift) / (RISE * flight * flight);
  const along = ending ? 1 - air / flight : 0;
  const flying = air > 0 && air < flight;
  const landing = ending ? 0 : smooth(LANDINGS[0] - 0.5, LANDINGS[0] - 0.03, time);
  const over = ending
    ? 1 - smooth(BACK.lands - 0.35, LOOP, time)
    : smooth(THROW - 0.2, THROW + 0.3, time);
  const ball: Point = [
    five.x + (call.x - five.x) * along,
    flying ? lift : time < LEAVES ? depthAt(time) : -0.35,
    five.z + (call.z - five.z) * along,
  ];
  const close: Shot = {
    target: [ball[0], mix(-0.25, ball[1], flying ? 1 : 0), ball[2]],
    distance: mix(mix(AWAY.waiting, AWAY.landing, landing), AWAY.lens, high ** 1.5) * back,
    pitch: mix(mix(PITCH.waiting, PITCH.flight, over), PITCH.landing, landing),
    yaw: 0,
    focus: [ball[0], ball[1] + RADIUS * 0.8, ball[2]],
  };

  // The dialling is watched from over the keypad, following the ball from key to key
  const number = NUMBERS[loop % NUMBERS.length]!;
  const path = [...number.slice(1), CALL].map((key) => keys[key]!);
  let follow = { x: path[0]!.x, z: path[0]!.z };
  for (let i = 1; i < path.length; i++) {
    const t = smooth(LANDINGS[i - 1]!, LANDINGS[i]!, time);
    follow = { x: mix(follow.x, path[i]!.x, t), z: mix(follow.z, path[i]!.z, t) };
  }
  // It drifts, so a still picture never stands still, and leans in while somebody answers
  const drift = Math.sin(((time / LOOP) * 2 - 0.3) * Math.PI) * 0.09;
  const push = smooth(LANDINGS[6], LANDINGS[6] + 1.4, time) * 0.1;
  const wide: Shot = { ...whole, distance: whole.distance * (1 - push), yaw: whole.yaw + drift };
  const dialling: Shot = {
    target: [
      mix(whole.target[0], follow.x, near.follows),
      whole.target[1],
      mix(whole.target[2], follow.z - 2.5, near.follows),
    ],
    distance: whole.distance * near.dialling,
    pitch: whole.pitch,
    yaw: whole.yaw + drift,
  };

  // For the chord it falls onto the twelve keys with the crowd, which kicks it back a little
  const kick = time > CROWD.all ? Math.exp((CROWD.all - time) * 9) * 0.05 : 0;
  const middle = { x: keys[8]!.x, z: (keys[2]!.z + keys[0]!.z) / 2 };
  const crowd: Shot = {
    target: [mix(middle.x, whole.target[0], 0.72), 0, middle.z - 0.35],
    distance: whole.distance * near.crowd * (1 - kick),
    pitch: 1.05,
    yaw: 0,
  };

  let shot = between(close, dialling, smooth(LANDINGS[0] + 0.2, LANDINGS[1] - 0.1, time));
  shot = between(shot, wide, smooth(LANDINGS[5] + 0.15, LANDINGS[6] + 0.1, time));
  shot = between(shot, crowd, smooth(CROWD.all - 0.75, CROWD.all - 0.02, time));
  return between(shot, close, smooth(BACK.leaves - 0.12, BACK.leaves + 0.4, time));
}
