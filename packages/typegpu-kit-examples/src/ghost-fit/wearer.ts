// Nobody's part: a queue of acts played one after another, and what a pull on the cloth does to
// whoever is wearing it

import { vec3, type Vec3 } from 'math';
import { d } from 'typegpu';
import {
  curtsy,
  ease,
  groove,
  huff,
  idle,
  lapels,
  mix,
  ramp,
  smoothDown,
  stand,
  STRIDE,
  twirl,
  vogue,
  walk,
  type Gait,
} from './moves.ts';
import type { Pose } from './body.ts';
import type { GarmentName } from './garments.ts';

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

/** Walks to `to` in `seconds`. */
export const go = (to: Readonly<Place>, seconds: number, gait: Gait = 'walk'): Act => ({
  seconds,
  play(goal, u, _t, from) {
    const way = Math.hypot(to.x - from.x, to.z - from.z);
    // Off a standing start and back to one
    const s = u - Math.sin(u * TAU) * 0.09;
    // A first step out of a photograph is a long one
    const gone = gait === 'strut' ? s ** 0.72 : s;
    goal.x = mix(from.x, to.x, gone);
    goal.z = mix(from.z, to.z, gone);
    const heading = Math.atan2(to.x - from.x, to.z - from.z) * 0.62;
    const facing = gait === 'back' ? 0 : heading * ramp(0, 0.2, u) * (1 - ramp(0.7, 1, u));
    goal.turn = mix(from.turn, to.turn, ramp(0.5, 1, u)) + facing;
    walk(goal, ((gait === 'back' ? -1 : 1) * way * s) / STRIDE, gait);
  },
});

/** Turns `times` round while moving as `move` says. */
export const spin = (
  times: number,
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
    goal.turn = from.turn + times * TAU * s;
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

  /** From the wearer's own axes to the world. */
  const outward = (at: Vec3): Vec3 => {
    const [x, y, z] = vec3.rotateY(vec3.create(), at, [0, 0, 0], pose.turn);
    return [x + pose.x, y, z + pose.z];
  };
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

    /** From the world to the wearer's own axes. */
    inward(at: Vec3): Vec3 {
      const off: Vec3 = [at[0] - pose.x, at[1], at[2] - pose.z];
      return vec3.rotateY(off, off, [0, 0, 0], -pose.turn);
    },
    outward,
    /** Where the feet are on the floor, x and z of the left and the right, and their weight on it. */
    footing() {
      const left = outward(pose.footL);
      const right = outward(pose.footR);
      return {
        feet: d.vec4f(left[0], left[2], right[0], right[2]),
        weight: d.vec2f(1 - ramp(0.1, 0.2, left[1]), 1 - ramp(0.1, 0.2, right[1])),
      };
    },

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
      this.perform(
        this.away ? [go(HOME, Math.max(0.7, far * 0.9), goal.z > HOME.z ? 'back' : 'walk')] : [],
      );
    },

    /** Moves on by `dt` seconds, minding `pull` or else a pointer at `notice`, in its own axes. */
    update(dt: number, pull: Pull | undefined, notice: Readonly<Vec3> | undefined) {
      clock += dt;
      if (!playing) start();
      goal.hands = 0;
      goal.grasping = 0;
      goal.breath = Math.sin(clock * 1.9);
      if (playing) {
        since += dt;
        const u = Math.min(1, since / playing.seconds);
        playing.play(goal, u, since, from);
        if (u >= 1) playing = undefined;
      } else {
        idle(goal, clock);
        goal.turn *= Math.exp(-dt * 3);
      }

      if (pull) heed(goal, pull);
      else if (notice) glance(goal, notice);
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
  // Takes hold, waits a moment, then yanks it back, twice
  const t = age - REACH - 0.15;
  const first = ramp(0, 0.14, t) * (0.8 - 0.4 * ramp(0.3, 0.75, t));
  return first + ramp(1.05, 1.19, t) * 0.5;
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
  // Leans away from a pull, over to the cloth to take hold of it, and away again to tug
  const reach = ramp(REACH - 0.35, REACH, age);
  const over = high ? 0 : reach * (1 - Math.min(1, tugAt(age) * 1.4));
  goal.bend[2] += lean * early * (high ? -0.2 : mix(0.2, -0.24, over)) * (1 + tugAt(age) * 0.6);
  goal.bend[1] += side * seen * 0.5 - side * tugAt(age) * 0.35;
  goal.bend[0] += seen * (high ? 0.02 : 0.2) - tugAt(age) * 0.12;
  goal.nod[1] += side * seen * 0.5;
  goal.nod[0] += seen * 0.35;
  const elbow = side > 0 ? goal.elbowL : goal.elbowR;
  // The hand goes out to the cloth stretched between the body and the pointer, and pulls it in
  const root: Vec3 = high ? [...taken] : [side * 0.14, 1.03, taken[2] * 0.5];
  vec3.lerp(goal.grasp, root, now, 0.52 - tugAt(age) * 0.43);
  goal.grasp[1] = Math.max(0.72, goal.grasp[1] - 0.05);
  goal.grasp[2] += 0.06;
  goal.grasping = side * reach;
  elbow[0] = mix(elbow[0], side * 0.9, reach);
  elbow[1] = mix(elbow[1], 0.4, reach);
  elbow[2] = mix(elbow[2], -0.6, reach);
}

/** Turns `goal` to a pointer beside the clothes, and draws back from it a little. */
function glance(goal: Pose, [x, y]: Readonly<Vec3>) {
  const beside = Math.abs(x);
  const near = (1 - ramp(0.45, 0.95, beside)) * (1 - ramp(1.7, 2, y));
  const side = Math.tanh(x / 0.2) * near;
  goal.nod[1] += side * 0.5;
  goal.nod[0] += near * (1.35 - y) * 0.4;
  goal.tilt[1] += side * 0.22;
  goal.bend[1] += side * 0.46;
  goal.bend[2] -= side * 0.1;
  goal.hips[0] -= side * 0.045;
}

/** What the wearer does once the cloth is let go. */
export const smoothing = act(1.35, smoothDown);
export const indignant: readonly Act[] = [smoothing, act(1.5, (goal, _u, t) => huff(goal, t))];
export const thanks: readonly Act[] = [act(1.5, curtsy)];
/** What each garment is for, once it is out of the picture. */
export const turns: Record<GarmentName, readonly Act[]> = {
  dress: [
    spin(2, 2.9, twirl),
    act(1.25, (goal, u, t) => vogue(goal, t, ramp(0, 0.45, u))),
    smoothing,
  ],
  hoodie: [act(4.2, (goal, _u, t) => groove(goal, t))],
  coat: [
    spin(1, 1.7, twirl),
    act(1.7, lapels),
    act(1.1, (goal, u, t) => vogue(goal, t, ramp(0, 0.45, u))),
  ],
};
