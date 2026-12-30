// What plays with nobody there: one ball dials a number, somebody answers, and the crowd drops in

import type { Dial } from './dial.ts';
import { RADIUS } from './balls.ts';
import { ticksIn, type Flock, type Point } from './flock.ts';
import { CALL, type Layout } from './layout.ts';
import { RATE } from './state.ts';

/** The numbers dialled, one a loop, and whom each reaches. Each begins where the ball waits. */
const NUMBERS = [
  [5, 5, 5, 2, 4, 6, 8],
  [5, 1, 9, 3, 7, 5, 0],
  [5, 2, 6, 8, 4, 2, 5],
  [5, 8, 0, 9, 6, 3, 2],
] as const;
/** Seconds into a loop: the first throw, each landing after it, and the call. */
const THROW = 0.75;
/** When it leaves the fabric after that, and how high it flies: four times this by seconds squared. */
const LEAVES = THROW + 0.1;
const RISE = 19;
const LANDINGS = [2.0, 2.62, 3.16, 3.7, 4.24, 4.78, 5.85] as const;
/** The crowd's landings: the first of a wave, the gap between two keys, then all at once. */
const CROWD = { first: 8.15, gap: 0.075, all: 9.75, second: 10.65, last: 11.55 };
/** The last ball drops back into its key. */
const RETURN = 12.2;
export const LOOP = 13.1;
/** The slow moments: around each, how much of real time passes, and how long before and after. */
const SLOW = [
  { at: LANDINGS[0], pace: 0.28, before: 0.04, after: 0.17 },
  { at: CROWD.all, pace: 0.3, before: 0.1, after: 0.1 },
] as const;
/** The share of the whole view's distance the dialling is watched from, and how far it follows. */
const DIALLING = {
  wide: { closer: 0.66, follows: 0.6 },
  tall: { closer: 0.86, follows: 0.25 },
} as const;
/** How deep the waiting ball is held. */
const DEEP = -0.98;

/** The keys as they lie, row by row, which is how the wave runs. */
const ORDER = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 11] as const;
/** Whose key each ball of the crowd takes for its second jump: two along, across the rows. */
const SWAPS = ORDER.map((_, i) => ORDER[(i + 4) % ORDER.length]!);

const HERO = 0;

export interface Shot {
  readonly target: Point;
  readonly distance: number;
  readonly pitch: number;
  readonly yaw: number;
  /** What is in focus, if not the target. */
  readonly focus?: Point;
}

const mix = (a: number, b: number, t: number) => a + (b - a) * t;
const smooth = (from: number, to: number, x: number) => {
  const t = Math.min(Math.max((x - from) / (to - from), 0), 1);
  return t * t * (3 - 2 * t);
};

const wait = (layout: Layout): Point => [layout.keys[5]!.x, DEEP, layout.keys[5]!.z + 0.02];

export function createShow(flock: Flock, dial: Dial) {
  let time = 0;
  let loop = 0;
  /** The tick the loop began at. */
  let origin = 0;

  const tickAt = (seconds: number) => origin + ticksIn(seconds);
  const passed = (at: number, before: number) => before <= at && time > at;

  /** Gives the first ball its whole way at once, so it needs no answer to keep time. */
  const dialled = () => {
    const number = NUMBERS[loop % NUMBERS.length]!;
    dial.caller = loop;
    const start = flock.at(HERO)?.landings ?? 0;
    LANDINGS.forEach((at, i) => {
      flock.order(HERO, start + i, 'key', number[i + 1] ?? CALL, tickAt(at));
    });
    flock.order(HERO, start + LANDINGS.length, 'stay');
    return start;
  };
  let start = 0;

  return {
    /** How much of real time passes now. */
    get pace() {
      let pace = 1;
      for (const { at, pace: slow, before, after } of SLOW) {
        const near = smooth(at - before - 0.05, at - before, time);
        pace = Math.min(
          pace,
          mix(1, slow, near * (1 - smooth(at + after, at + after + 0.12, time))),
        );
      }
      return pace;
    },
    /** Begins a loop with the ball held in its key, at once or by dropping it there first. */
    begin(layout: Layout, tick: number, dropping: boolean) {
      time = dropping ? RETURN : 0;
      origin = tick - ticksIn(time);
      if (dropping) return;
      flock.place(HERO, [layout.keys[5]!.x, 0.45, layout.keys[5]!.z]);
      flock.hold(HERO, wait(layout));
      dial.clear();
      dial.type(5);
      start = dialled();
    },
    stop() {
      for (let ball = 0; ball < 13; ball++) flock.remove(ball);
    },
    /** Plays on to a tick of the simulation. */
    update(tick: number, layout: Layout, viewer: Point) {
      const before = time;
      time = (tick - origin) / RATE;
      const { keys, display } = layout;
      if (passed(THROW, before)) flock.hold(HERO);
      if (time > THROW && time < 1.7) flock.gaze(HERO, viewer);
      else if (passed(1.7, before)) flock.gaze(HERO);
      if (passed(LANDINGS[6] + 0.35, before)) {
        flock.gaze(HERO, [display.x + 3, display.y, display.z]);
      }

      ORDER.forEach((key, i) => {
        const ball = i + 1;
        const lands = CROWD.first + i * CROWD.gap;
        if (!passed(lands - 0.62, before)) return;
        flock.drop(ball, keys[key]!, 9, lands - time);
        flock.order(ball, 1, 'key', key, tickAt(CROWD.all));
        flock.order(ball, 2, 'key', SWAPS[i]!, tickAt(CROWD.second + i * CROWD.gap * 0.6));
        flock.order(ball, 3, 'key', SWAPS[i]!, tickAt(CROWD.last));
        flock.order(ball, 4, 'away');
      });
      [CROWD.all, CROWD.second, CROWD.last].forEach((at, step) => {
        if (passed(at, before)) dial.burst(step);
      });
      // The voice throws the ball off the call key
      if (passed(CROWD.first - 0.1, before)) {
        flock.gaze(HERO);
        flock.order(HERO, start + LANDINGS.length, 'key', CALL, tickAt(CROWD.all - 0.6));
        flock.order(HERO, start + LANDINGS.length + 1, 'key', CALL, tickAt(CROWD.second));
        flock.order(HERO, start + LANDINGS.length + 2, 'away');
      }
      if (passed(RETURN, before)) {
        for (let ball = 1; ball < 13; ball++) flock.remove(ball);
        flock.drop(HERO, keys[5]!, 9, 0.6);
        flock.order(HERO, 1, 'stay');
      }
      if (passed(RETURN + 0.62, before)) flock.hold(HERO, wait(layout));
      if (time >= LOOP) {
        loop++;
        time -= LOOP;
        origin += ticksIn(LOOP);
        dial.clear();
        dial.type(5);
        start = dialled();
      }
    },

    /** Where the camera stands in a picture of an `aspect`, between `close` on the waiting ball and `whole` for the rest. */
    shot(layout: Layout, whole: Shot, aspect: number): Shot {
      const [x, , z] = wait(layout);
      const near = 1 - smooth(2.2, 2.62, time) + smooth(RETURN - 0.15, LOOP - 0.15, time);
      // The first throw comes straight at the lens, which waits for it over the key
      const air = Math.max(time - LEAVES, 0);
      const flight = LANDINGS[0] - LEAVES;
      const lift = time < 3 ? Math.max(air * (flight - air), 0) * RISE : 0;
      const high = lift / ((RISE * flight * flight) / 4);
      const over = smooth(THROW - 0.3, THROW + 0.25, time) * (1 - smooth(2.1, 2.9, time));
      const close: Shot = {
        target: [x, -0.3 + lift, z],
        distance: mix(6.4, 2.5, high ** 1.5) * Math.max(0.85 * Math.sqrt(1.3 / aspect), 1),
        pitch: mix(1.12, 1.4, over),
        yaw: 0,
      };

      // The dialling is watched from closer, following the ball from key to key
      const number = NUMBERS[loop % NUMBERS.length]!;
      const keys = [...number.slice(1), CALL].map((key) => layout.keys[key]!);
      let follow = { x: keys[0]!.x, z: keys[0]!.z };
      for (let i = 1; i < keys.length; i++) {
        const t = smooth(LANDINGS[i - 1]!, LANDINGS[i]!, time);
        follow = { x: mix(follow.x, keys[i]!.x, t), z: mix(follow.z, keys[i]!.z, t) };
      }
      const wide = smooth(LANDINGS[5] + 0.2, LANDINGS[6] + 0.1, time);
      const { closer, follows } = DIALLING[layout.name];
      const step = mix(closer, 1, wide);
      const lean = (1 - wide) * follows;
      const mid: Point = [
        mix(whole.target[0], follow.x, lean),
        whole.target[1],
        mix(whole.target[2], follow.z - 2.5, lean),
      ];

      // It drifts, so a still picture never stands still, and every landing of the crowd kicks it
      const drift = Math.sin(((time / LOOP) * 2 - 0.3) * Math.PI) * 0.09;
      const push = smooth(LANDINGS[6], LANDINGS[6] + 1.6, time) * (1 - smooth(7.7, 8.4, time));
      let kick = 0;
      for (const at of [CROWD.all, CROWD.second, CROWD.last]) {
        if (time > at) kick += Math.exp((at - time) * 9);
      }
      return {
        target: [
          mix(mid[0], close.target[0], near),
          mix(mid[1], close.target[1], near),
          mix(mid[2], close.target[2], near),
        ],
        distance:
          mix(whole.distance * step * (1 - push * 0.1), close.distance, near) * (1 - kick * 0.045),
        pitch: mix(whole.pitch, close.pitch, near),
        yaw: mix(whole.yaw + drift, close.yaw, near),
        ...(near > 0.5 && {
          focus: [
            x,
            Math.max(lift, time > THROW && time < LANDINGS[0] ? 0 : DEEP) + RADIUS * 0.7,
            z,
          ],
        }),
      };
    },
  };
}

export type Show = ReturnType<typeof createShow>;
