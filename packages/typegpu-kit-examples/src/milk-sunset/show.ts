// What happens when: the evening that plays by itself, and what a hand changes. CPU only

import { clock } from '@typegpu/kit';
import { REACH, SEA, TOP } from './glass.ts';

/** Seconds the evening takes from one clear glass to the next. */
const EVENING = 15;
/** Seconds without a touch before it plays by itself again. */
const PATIENCE = 7;
/** Where a drop starts, its radius and the pull on it. */
const HIGH = 4.25;
export const DROP = 0.085;
const FALL = 7.5;
/** Seconds after a drop lands until its milk begins to settle, and until it has. */
const SETTLE = { from: 1.5, over: 2.4, rate: 1.1 };
/** The torch's bearing from straight behind the glass, and its lens's height. */
export const BEARING = 1.75;
export const HEIGHTS = [0.8, 2.75] as const;
export const MOST_MILK = 4;

const smooth = (from: number, to: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - from) / (to - from)));
  return t * t * (3 - 2 * t);
};
const mix = (a: number, b: number, t: number) => a + (b - a) * t;

export function createShow() {
  const state = {
    time: 0,
    bearing: -0.1,
    height: 1.95,
    zoom: 0,
    /** Drops in the glass. */
    milk: 0,
    drop: { x: 0, y: HIGH, z: 0, radius: 0 },
    /** Seconds since the last drop landed. */
    since: 60,
    swell: 1,
    boat: { x: -0.2, z: -0.02, heading: 1.2 },
    stir: { at: [0, 0, 0] as [number, number, number], push: [0, 0, 0] as [number, number, number] },
    /** What a step leaves of the milk. */
    keep: 1,
    olive: 5,
  };
  let speed = 0;
  let falling = false;
  /** Milk that lands with the next step, and the speed it lands at. */
  let landing = 0;
  let touched = -1e3;
  let played = 0;
  let poured = false;
  let clearing = false;
  let olive = false;
  const goal = { bearing: -0.1, height: 1.95, zoom: 0 };

  const release = (x: number, z: number) => {
    if (falling) {
      return;
    }
    falling = true;
    speed = 0.6;
    state.drop.x = x;
    state.drop.z = z;
    state.drop.y = HIGH;
  };

  /** The evening at `t` seconds: one drop, the sun going down into it, and the way back out. */
  const play = (t: number) => {
    if (!poured && t > 0.05) {
      poured = true;
      release(-0.04, -0.1);
    }
    goal.height = t < 12 ? mix(1.9, 1.17, smooth(0.8, 8.5, t)) : mix(1.17, 1.9, smooth(12, 14.4, t));
    goal.bearing = mix(-0.16, 0.05, smooth(0, 9, t)) - 0.21 * smooth(12, 14.6, t);
    goal.zoom = smooth(2.4, 6.4, t) * (1 - smooth(9.2, 11.6, t));
    state.boat.x = mix(-0.36, 0.02, smooth(0, 13, t)) - 0.38 * smooth(13, 15, t);
    clearing = t > 12.3 && t < 14.8;
  };

  return {
    state,
    /** Milk the drop that is landing brings to this step, 0 otherwise. */
    take() {
      const milk = landing;
      landing = 0;
      return milk;
    },
    /** How fast the milk settles now, per second. */
    get settling() {
      return SETTLE.rate * smooth(SETTLE.from, SETTLE.from + SETTLE.over, state.since);
    },
    get idle() {
      return state.time - touched > PATIENCE;
    },
    touch() {
      if (state.time - touched > PATIENCE) {
        clearing = false;
      }
      touched = state.time;
      goal.zoom = 0;
    },
    aim(bearing: number, height: number) {
      goal.bearing = Math.min(BEARING, Math.max(-BEARING, bearing));
      goal.height = Math.min(HEIGHTS[1], Math.max(HEIGHTS[0], height));
    },
    release,
    toggleOlive() {
      olive = !olive;
    },
    update(dt: number) {
      state.time += dt;
      if (state.time - touched > PATIENCE) {
        if (touched > 0) {
          // Back from a hand: change the glass first
          touched = -1e3;
          played = 12.3;
        }
        played += dt;
        if (played >= EVENING) {
          played -= EVENING;
          poured = false;
        }
        play(played);
      }
      state.since += dt;
      if (falling) {
        speed += FALL * dt;
        state.drop.y -= speed * dt;
        state.drop.radius = DROP;
        if (state.drop.y < TOP + 0.02) {
          falling = false;
          landing = 1;
          state.milk = Math.min(MOST_MILK, state.milk + 1);
          state.since = 0;
          state.drop.radius = 0;
          state.swell = Math.min(2, state.swell + 0.25);
        }
      }
      state.keep = clearing ? 0.955 : 1;
      if (clearing) {
        state.milk *= 0.955 ** (dt * 60);
        if (state.milk < 0.01) {
          state.milk = 0;
        }
      }
      const quick = clock.ease(dt, 9);
      state.bearing += (goal.bearing - state.bearing) * quick;
      state.height += (goal.height - state.height) * quick;
      state.zoom += (goal.zoom - state.zoom) * clock.ease(dt, 5);
      state.swell += (1 - state.swell) * clock.ease(dt, 0.7);
      state.olive += ((olive ? SEA + 1.12 : 5) - state.olive) * clock.ease(dt, 3.4);
    },
    /** The torch's lens in the scene. */
    torch(): [number, number, number] {
      return [
        Math.sin(state.bearing) * REACH,
        state.height,
        -Math.cos(state.bearing) * REACH,
      ];
    },
  };
}
export type Show = ReturnType<typeof createShow>;
