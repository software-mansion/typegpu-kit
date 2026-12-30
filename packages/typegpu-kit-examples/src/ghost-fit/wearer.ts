// Nobody's part: a queue of acts played one after another, and what a pull on the cloth does to
// whoever is wearing it

import { vec3, type Vec3 } from 'math';
import { stand, ease, idle, mix, ramp, STRIDE, walk, curtsy, smoothDown } from './moves.ts';
import type { Pose } from './body.ts';

const TAU = Math.PI * 2;

/** One act: how long, and the pose `u` of the way through it, `t` seconds in. */
export interface Act {
  readonly seconds: number;
  readonly play: (goal: Pose, u: number, t: number, from: Readonly<Place>) => void;
  /** Called as it starts. */
  readonly begin?: () => void;
}
interface Place {
  x: number;
  z: number;
  turn: number;
}

/** Where the wearer stands in the photograph. */
export const HOME: Readonly<Place> = { x: 0, z: -0.35, turn: 0 };
/** Radians a second at which the pose follows the act it plays. */
const SNAP = 13;

/** An act that stays where it is and moves as `move` says. */
export const act = (
  seconds: number,
  move: (goal: Pose, u: number, t: number) => void,
  begin?: () => void,
): Act => ({ seconds, play: move, ...(begin && { begin }) });

/** Walks to `to` in `seconds`, ahead or backwards. */
export const go = (to: Readonly<Place>, seconds: number, back = false): Act => ({
  seconds,
  play(goal, u, _t, from) {
    const way = Math.hypot(to.x - from.x, to.z - from.z);
    // Off a standing start and back to one
    const s = u - Math.sin(u * TAU) * 0.09;
    goal.x = mix(from.x, to.x, s);
    goal.z = mix(from.z, to.z, s);
    const heading = Math.atan2(to.x - from.x, to.z - from.z) * 0.62;
    const facing = back ? 0 : heading * ramp(0, 0.2, u) * (1 - ramp(0.7, 1, u));
    goal.turn = mix(from.turn, to.turn, ramp(0.5, 1, u)) + facing;
    walk(goal, ((back ? -1 : 1) * way * s) / STRIDE + 0.55, back);
  },
});

/** Turns `turns` times round while moving as `move` says. */
export const spin = (
  turns: number,
  seconds: number,
  move: (goal: Pose, u: number, t: number) => void,
): Act => ({
  seconds,
  play(goal, u, t, from) {
    // Winds up over the first third and down over the last, at one speed between
    const third = 0.3;
    const rate = 1 / (1 - third);
    const s =
      u < third
        ? (u * u * rate) / (2 * third)
        : u > 1 - third
          ? 1 - ((1 - u) ** 2 * rate) / (2 * third)
          : rate * (u - third / 2);
    goal.turn = from.turn + turns * TAU * s;
    move(goal, u, t);
  },
});

export interface Pull {
  /** Where the cloth was taken, in the wearer's own axes, and where the pointer holds it now. */
  readonly taken: Vec3;
  readonly now: Vec3;
  /** Seconds since. */
  age: number;
}

export function createWearer() {
  const pose = stand();
  const goal = stand();
  Object.assign(pose, HOME);
  Object.assign(goal, HOME);
  idle(pose, 0);
  let queue: Act[] = [];
  let playing: Act | undefined;
  let since = 0;
  let clock = 0;
  const from: Place = { ...HOME };
  /** The reader's own turn of the model, and how fast it still goes. */
  const dial = { turn: 0, speed: 0, held: false };
  let shown = 0;

  const start = () => {
    playing = queue.shift();
    since = 0;
    from.x = goal.x;
    from.z = goal.z;
    goal.turn = Math.atan2(Math.sin(goal.turn), Math.cos(goal.turn));
    from.turn = goal.turn;
    playing?.begin?.();
  };

  return {
    pose,
    dial,
    get busy() {
      return playing !== undefined || queue.length > 0;
    },

    /** Plays `acts` next, instead of what was planned, or after it. */
    perform(acts: readonly Act[], after = false) {
      if (!after) {
        queue = [];
        playing = undefined;
      }
      queue.push(...acts);
    },
    /** Whether the wearer is out of the photograph. */
    get away() {
      return Math.hypot(goal.x - HOME.x, goal.z - HOME.z) > 0.05;
    },
    /** Drops what was planned, and walks home if away from it. */
    home() {
      const far = Math.hypot(goal.x - HOME.x, goal.z - HOME.z);
      this.perform(this.away ? [go(HOME, Math.max(0.7, far * 0.9), goal.z > HOME.z)] : []);
    },

    /** Moves on by `dt` seconds, minding `pull` while the cloth is held. */
    update(dt: number, pull: Pull | undefined) {
      clock += dt;
      if (!playing) start();
      goal.hands = 0;
      if (playing) {
        since += dt;
        const u = Math.min(1, since / playing.seconds);
        playing.play(goal, u, since, from);
        if (u >= 1) playing = undefined;
      } else {
        idle(goal, clock);
        goal.turn *= Math.exp(-dt * 3);
      }
      goal.breath = Math.sin(clock * 1.9);

      if (pull) heed(goal, pull);
      ease(pose, goal, 1 - Math.exp(-dt * SNAP));
      pose.breath = goal.breath;
      pose.x = goal.x;
      pose.z = goal.z;

      // Lets go of, the model turns on, then comes round to the front again by the shorter way
      if (!dial.held) {
        dial.turn += dial.speed * dt;
        dial.speed *= Math.exp(-dt * 2.2);
        const rest = Math.abs(dial.speed) < 0.6 ? 1 - Math.exp(-dt * 1.4) : 0;
        dial.turn -= Math.atan2(Math.sin(dial.turn), Math.cos(dial.turn)) * rest;
      }
      shown += (dial.turn - shown) * (1 - Math.exp(-dt * 16));
      pose.turn = goal.turn + shown;
    },
  };
}
export type Wearer = ReturnType<typeof createWearer>;

/** Seconds of a pull before it is noticed, and before a hand comes for the cloth. */
const NOTICE = 0.35;
const REACH = 0.9;

/** How far the wearer's hand has pulled the cloth back, `age` seconds into a pull. */
export function tugAt(age: number) {
  if (age < REACH) return 0;
  const t = age - REACH;
  const yank = Math.max(0, Math.sin(t * 5.2)) ** 2;
  return Math.min(0.85, t * 0.16 + yank * 0.45);
}

/** Bends `goal` to a pull: dragged along at first, then turning to it, then a hand on the cloth. */
function heed(goal: Pose, { taken, now, age }: Pull) {
  const drag = vec3.sub(vec3.create(), now, taken);
  const length = vec3.length(drag);
  const strong = Math.min(1, length / 0.45);
  const side = taken[0] >= 0 ? 1 : -1;
  const early = ramp(0, 0.25, age) * strong;
  const seen = ramp(NOTICE, NOTICE + 0.35, age);
  const lean = Math.max(-1, Math.min(1, drag[0] / 0.5));
  const high = taken[1] > 0.95 ? 1 : 0;
  // The part that is pulled goes with it, the rest leans away
  goal.hips[0] += lean * early * (high ? -0.03 : 0.07);
  goal.hips[2] += Math.max(-0.05, Math.min(0.06, drag[2] * 0.15)) * early;
  goal.bend[2] += lean * early * (high ? -0.2 : 0.17) * (1 + tugAt(age) * 0.6);
  goal.bend[1] += side * seen * 0.5 - side * tugAt(age) * 0.35;
  goal.bend[0] += seen * (high ? 0.02 : 0.2) - tugAt(age) * 0.12;
  goal.nod[1] += side * seen * 0.5;
  goal.nod[0] += seen * 0.35;
  const reach = ramp(REACH - 0.35, REACH, age);
  const hand = side > 0 ? goal.handL : goal.handR;
  const elbow = side > 0 ? goal.elbowL : goal.elbowR;
  // The hand goes to the cloth between the body and the pointer
  const grab: Vec3 = [
    taken[0] + drag[0] * 0.25 + side * 0.06,
    Math.max(0.72, taken[1] + drag[1] * 0.2) - 1.2,
    taken[2] + drag[2] * 0.25 + 0.05,
  ];
  for (let k = 0; k < 3; k++) hand[k] = mix(hand[k]!, grab[k]!, reach);
  elbow[0] = mix(elbow[0], side * 0.9, reach);
  elbow[1] = mix(elbow[1], 0.4, reach);
  elbow[2] = mix(elbow[2], -0.6, reach);
}

/** What the wearer does once the cloth is let go. */
export const indignant: readonly Act[] = [act(1.35, smoothDown)];
export const thanks: readonly Act[] = [act(1.5, curtsy)];
