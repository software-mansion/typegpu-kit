// The balls as the CPU sees them: the orders it gives, and what the GPU reports back

import { readback, type Frame } from '@typegpu/kit';
import { d, type TgpuRoot } from 'typegpu';
import { RADIUS } from './balls.ts';
import type { Key } from './layout.ts';
import { BALLS, GO, HOPS, RATE, type State } from './state.ts';

export type Point = readonly [x: number, y: number, z: number];

export interface Landing {
  readonly ball: number;
  readonly key: number;
  /** Its number since the ball was last placed, from 1. */
  readonly count: number;
  /** The speed it came down with. */
  readonly speed: number;
}

const ZERO = d.vec4f();

export function createFlock(root: TgpuRoot, state: State) {
  const orders = Array.from({ length: BALLS }, () => ({
    position: d.vec3f(0, -40, 0),
    stamp: 0,
    velocity: d.vec3f(),
    live: 0,
    hold: d.vec4f(),
    gaze: d.vec4f(),
    next: Array.from({ length: HOPS }, () => d.vec4f(0, 0, 0, -1)),
  }));
  const report = readback.create(root, state.balls.buffer, {
    decode: (balls) =>
      balls.map(({ stamp, landings, key, goal, riding, impact, position }) => ({
        stamp,
        landings,
        key,
        goal,
        riding: riding === 1,
        impact,
        position,
      })),
  });
  /** Landings already reported, by ball. */
  const heard = Array.from({ length: BALLS }, () => 0);
  let changed = true;
  let gravity = 1;

  const flock = {
    /** Sets the gravity that `place` aims by. */
    set gravity(value: number) {
      gravity = value;
    },
    /** What the GPU last said of `ball`, unless it was placed anew since. */
    at(ball: number) {
      const seen = report.latest?.[ball];
      return seen?.stamp === orders[ball]!.stamp && orders[ball]!.live ? seen : undefined;
    },
    isAway: (ball: number) => orders[ball]!.live === 0,
    /** How many balls to draw to have drawn every one that is not away. */
    get count() {
      return orders.findLastIndex(({ live }) => live > 0) + 1;
    },

    /** Puts `ball` at `from` with a velocity, forgetting every order it had. */
    place(ball: number, from: Point, velocity: Point = [0, 0, 0]) {
      const order = orders[ball]!;
      order.position = d.vec3f(...from);
      order.velocity = d.vec3f(...velocity);
      order.stamp++;
      order.live = 1;
      order.hold = ZERO;
      order.gaze = ZERO;
      flock.forget(ball);
      heard[ball] = 0;
      changed = true;
    },
    /** Drops `ball` from `height` over `key`, to land there after `seconds`. */
    drop(ball: number, key: Key, height: number, seconds: number) {
      const down = (RADIUS - height) / seconds + 0.5 * gravity * seconds;
      flock.place(ball, [key.x, height, key.z], [0, down, 0]);
    },
    remove(ball: number) {
      if (orders[ball]!.live === 0) return;
      orders[ball]!.live = 0;
      changed = true;
    },
    clear() {
      for (let ball = 0; ball < BALLS; ball++) flock.remove(ball);
    },
    /** Holds `ball` at a point as a finger does, or lets it go. */
    hold(ball: number, point?: Point) {
      orders[ball]!.hold = point ? d.vec4f(...point, 1) : ZERO;
      changed = true;
    },
    /** Turns its face to a point, wide-eyed if it is startled, or back to where it is going. */
    gaze(ball: number, point?: Point, startled = false) {
      const order = orders[ball]!;
      if (!point && order.gaze.w === 0) return;
      order.gaze = point ? d.vec4f(...point, startled ? 2 : 1) : ZERO;
      changed = true;
    },
    /** Tells `ball` what to do after its landing number `after`, 0 for how it starts. */
    order(ball: number, after: number, go: keyof typeof GO, key = 0, tick = 0) {
      orders[ball]!.next[after % HOPS] = d.vec4f(GO[go], key, tick, after);
      changed = true;
    },

    /** Forgets what `ball` was to do after its next landings. */
    forget(ball: number) {
      for (const next of orders[ball]!.next) next.w = -1;
      changed = true;
    },

    /** Calls `each` for the landings the GPU has reported since the last call. */
    landings(each: (landing: Landing) => void) {
      const seen = report.take();
      seen?.forEach((ball, i) => {
        if (ball.stamp !== orders[i]!.stamp || !orders[i]!.live) return;
        // More than one landing between two reports counts as the last
        if (ball.landings > heard[i]!) {
          each({ ball: i, key: ball.key, count: ball.landings, speed: ball.impact });
        }
        heard[i] = ball.landings;
      });
    },
    /** Uploads the orders that changed. */
    flush() {
      if (changed) state.orders.write(orders);
      changed = false;
    },
    capture(frame: Frame) {
      report.request();
      report.capture(frame);
    },
  };
  return flock;
}

export type Flock = ReturnType<typeof createFlock>;
export const ticksIn = (seconds: number) => Math.round(seconds * RATE);
