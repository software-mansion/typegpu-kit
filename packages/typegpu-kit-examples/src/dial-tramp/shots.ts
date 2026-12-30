// The idle loop's camera: close on a flying ball, low beside its landing, over the keypad, and wide

import { RADIUS } from './balls.ts';
import { CALLING } from './dial.ts';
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

/** How deep the waiting ball is held, at first and at the moment it is let go. */
export const DEEP = { from: -0.72, to: -0.92 };
/** How far the camera stands from the waiting ball, from one at the lens, and from a landing. */
const AWAY = { waiting: 6.2, lens: 2.35, landing: 5 };
/** How it looks down on the ball: waiting, in flight, and low beside the landing. */
const PITCH = { waiting: 1.12, flight: 1.4, landing: 0.7 };
/** Shares of the whole view's distance, how far the camera follows the dialling
 *  ball, and how low it is for the chord. */
const NEARER = {
  wide: {
    dialling: 0.6,
    follows: 0.72,
    crowd: 0.83,
    low: 0.63,
    caller: { y: 0.75, distance: 14.4, aspect: 1.6 },
  },
  tall: {
    dialling: 0.88,
    follows: 0.2,
    crowd: 1,
    low: 0.78,
    caller: { y: 0.6, distance: 29, aspect: 0.462 },
  },
} as const;

/** When the call begins, when it is answered, and when the ball turns back to the viewer. */
const CALLS = LANDINGS[6];
export const ANSWER = CALLS + CALLING.answer;
export const TURNS = ANSWER + 0.46;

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

/**
 * The shot at `time` of loop number `loop`, for a picture of an `aspect` that `whole` fits.
 * The ball has `left` the call key for its first one at that time, or not yet.
 */
export function shotAt(
  time: number,
  loop: number,
  layout: Layout,
  whole: Shot,
  aspect: number,
  gravity: number,
  left: number,
): Shot {
  const { keys, display } = layout;
  const five = keys[5]!;
  const call = keys[CALL]!;
  const near = NEARER[layout.name];
  // A narrow picture steps back until a key fits across it
  const back = Math.max(0.85 * Math.sqrt(1.3 / aspect), 1);

  // Close on the ball: waiting, flying to the lens at either end of the loop, and landing
  const ending = time > CROWD.all;
  const [from, to] = ending ? [Math.min(left, time), BACK.lands] : [LEAVES, LANDINGS[0]];
  const flight = to - from;
  const air = Math.min(Math.max(time - from, 0), flight);
  const lift = (air * (flight - air) * gravity) / 2;
  const high = (4 * air * (flight - air)) / (flight * flight);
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
  const wide: Shot = { ...whole, yaw: whole.yaw + drift };
  const dialling: Shot = {
    target: [
      mix(whole.target[0], follow.x, near.follows),
      whole.target[1],
      mix(whole.target[2] - 1.3, follow.z - 2.5, near.follows * 0.6),
    ],
    distance: whole.distance * near.dialling,
    pitch: whole.pitch - 0.1,
    yaw: whole.yaw + drift,
  };

  // Whoever answers is seen from low behind the ball that called, which turns to them and back
  const away = { x: call.x - display.x, z: call.z - display.z };
  const heard =
    smooth(ANSWER - 0.12, ANSWER + 0.12, time) * (1 - smooth(TURNS - 0.05, TURNS + 0.1, time));
  const caller: Shot = {
    target: [call.x - away.x * 0.4, near.caller.y, call.z - away.z * 0.37],
    distance: near.caller.distance * Math.max(Math.sqrt(near.caller.aspect / aspect), 1),
    pitch: 0.36,
    yaw: Math.atan2(away.x, away.z) * 0.72,
    focus: [
      mix(call.x, display.x, heard),
      mix(-0.2, display.y, heard),
      mix(call.z, display.z, heard),
    ],
  };

  // The chord is seen low across the rows, under what the caller shouts, and kicks the camera
  const kick = time > CROWD.all ? Math.exp((CROWD.all - time) * 9) * 0.05 : 0;
  const crowd: Shot = {
    target: [whole.target[0] + 0.05, 0.4, whole.target[2] + 0.5],
    distance:
      whole.distance * near.crowd * (1 - kick) * (1 - 0.1 * smooth(CROWD.first, CROWD.all, time)),
    pitch: near.low,
    yaw: 0,
  };

  let shot = between(close, dialling, smooth(LANDINGS[0] + 0.2, LANDINGS[1] - 0.1, time));
  shot = between(shot, wide, smooth(LANDINGS[5] + 0.15, LANDINGS[6] + 0.1, time));
  shot = between(shot, caller, smooth(CALLS + 0.3, CALLS + 0.95, time));
  shot = between(shot, crowd, smooth(CROWD.first - 0.4, CROWD.first + 0.35, time));
  return between(shot, close, smooth(BACK.leaves - 0.12, BACK.leaves + 0.4, time));
}
