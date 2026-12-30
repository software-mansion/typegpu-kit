// The pizza under the finger: a hyperbolic drag, its glide, and the wander while nobody touches it

import { carry, compose, fold, home, identity, type Isometry, type Point } from './plane.ts';

/** How near the crust a finger still holds the pizza. */
const REACH = 0.94;
/** Seconds a throw glides, and seconds until the wander takes over again. */
const GLIDE = 0.7;
const REST = 2.2;
/** Seconds the wander takes to reach its speed. */
const RISE = 1.5;
/** The speed of a fast drag, in disk radii a second. */
const FAST = 1.6;
/** The wander's heading in radians, and radians it turns a second. */
const HEADING = 2.75;
const TURNING = 0.16;

const held = ([x, y]: Point): Point => {
  const by = Math.min(1, REACH / Math.max(Math.hypot(x, y), 1e-6));
  return [x * by, y * by];
};

export function createView(wander: number) {
  let map: Isometry = identity;
  let word = home;
  let finger: Point | null = null;
  let next: Point | null = null;
  let letting = false;
  /** Speed at the origin, in disk radii a second. */
  let speed: Point = [Math.cos(HEADING) * wander, Math.sin(HEADING) * wander];
  let idle = REST + RISE;
  let heading = HEADING;

  return {
    get map() {
      return map;
    },
    get word() {
      return word;
    },
    get idle() {
      return idle >= REST;
    },
    /** 0 at rest to about 1 for a fast drag. */
    get pace() {
      return Math.min(Math.hypot(...speed) / FAST, 1);
    },
    fast: FAST,

    drag(at: Point, start: boolean) {
      if (start) {
        finger = held(at);
        letting = false;
      }
      next = held(at);
      idle = 0;
    },
    /** Lets go, after the last stretch of the stroke. */
    release() {
      letting = true;
    },
    touch() {
      idle = 0;
    },

    /** The slice at a point of the disk, with the map that brings it to the triangle. */
    sliceAt(at: Point) {
      return fold(map, word, at);
    },

    /** Moves on by `dt` and returns the move, for whatever else lies on the pizza. */
    update(dt: number, pace: number): Isometry {
      let from: Point = [0, 0];
      let to: Point = [0, 0];
      if (finger && next) {
        [from, to] = [next, finger];
        // A step near the crust covers more pizza, as 1 / (1 - r²)
        const scale = 1 / (1 - from[0] ** 2 - from[1] ** 2) / Math.max(dt, 1e-3);
        const blend = 1 - Math.exp(-dt * 12);
        const step = [(from[0] - to[0]) * scale, (from[1] - to[1]) * scale] as const;
        speed = [
          speed[0] + (Math.max(-4, Math.min(4, step[0])) - speed[0]) * blend,
          speed[1] + (Math.max(-4, Math.min(4, step[1])) - speed[1]) * blend,
        ];
        finger = letting ? null : next;
      } else {
        idle += dt;
        heading += TURNING * dt;
        const on = Math.min(Math.max(idle - REST, 0) / RISE, 1);
        const goal = [Math.cos(heading) * pace * on, Math.sin(heading) * pace * on] as const;
        const blend = 1 - Math.exp(-dt / GLIDE);
        speed = [speed[0] + (goal[0] - speed[0]) * blend, speed[1] + (goal[1] - speed[1]) * blend];
        from = held([(speed[0] * dt) / 2, (speed[1] * dt) / 2]);
        to = [-from[0], -from[1]];
      }
      const move = carry(from, to);
      map = compose(map, move);
      // Back to the triangle at the origin, so the numbers stay small for ever
      const near = fold(map, word, [0, 0]);
      map = near.map;
      word = near.word;
      return move;
    },
  };
}
