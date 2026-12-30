// What plays with nobody there: one ball dials a number, somebody answers, and the crowd drops in

import type { Dial } from './dial.ts';
import { ticksIn, type Flock, type Point } from './flock.ts';
import { CALL, type Layout } from './layout.ts';

/** The numbers dialled, one a loop, and whom each reaches. Each begins where the ball waits. */
const NUMBERS = [
  [5, 5, 5, 2, 4, 6, 8],
  [5, 1, 9, 3, 7, 5, 0],
  [5, 2, 6, 8, 4, 2, 5],
  [5, 8, 0, 9, 6, 3, 2],
] as const;
/** Seconds into a loop: the first throw, each landing after it, and the call. */
const THROW = 0.75;
const LANDINGS = [2.0, 2.62, 3.16, 3.7, 4.24, 4.78, 5.85] as const;
/** The crowd's landings: the first of a wave, the gap between two keys, then all at once. */
const CROWD = { first: 8.15, gap: 0.075, all: 9.75, second: 10.65, last: 11.55 };
/** The last ball drops back into its key. */
const RETURN = 12.2;
export const LOOP = 13.1;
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
}

const mix = (a: number, b: number, t: number) => a + (b - a) * t;
const smooth = (from: number, to: number, x: number) => {
  const t = Math.min(Math.max((x - from) / (to - from), 0), 1);
  return t * t * (3 - 2 * t);
};

export function createShow(flock: Flock, dial: Dial) {
  let time = 0;
  let loop = 0;
  /** The tick the loop began at. */
  let origin = 0;

  const tickAt = (seconds: number) => origin + ticksIn(seconds);
  const passed = (at: number, before: number) => before <= at && time > at;
  const wait = (layout: Layout): Point => [layout.keys[5]!.x, DEEP, layout.keys[5]!.z + 0.02];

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
    get time() {
      return time;
    },
    /** Begins a loop with the ball held in its key, at once or by dropping it there first. */
    begin(layout: Layout, tick: number, dropping: boolean) {
      time = dropping ? RETURN : 0;
      origin = tick - ticksIn(time);
      if (dropping) return;
      flock.place(HERO, [layout.keys[5]!.x, 0.45, layout.keys[5]!.z]);
      flock.hold(HERO, wait(layout));
      dial.clear();
      dial.hit(5, 0.8);
      start = dialled();
    },
    stop() {
      for (let ball = 0; ball < 13; ball++) flock.gaze(ball);
      flock.hold(HERO);
    },
    update(dt: number, layout: Layout, viewer: Point) {
      const before = time;
      time += dt;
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
        dial.hit(5, 0);
        start = dialled();
      }
    },

    /** Where the camera stands, between `close` on the waiting ball and `whole` for the rest. */
    shot(layout: Layout, whole: Shot): Shot {
      const [x, , z] = wait(layout);
      const near = 1 - smooth(1.5, 2.2, time) + smooth(RETURN - 0.15, LOOP - 0.15, time);
      // The first throw comes straight at the lens, which rises with the ball and lets it go
      const air = Math.max(time - THROW - 0.1, 0);
      const lift = Math.max(air * (LANDINGS[0] - THROW - 0.1 - air), 0) * 19;
      const over = smooth(THROW - 0.3, THROW + 0.25, time) * (1 - smooth(LANDINGS[0], 3, time));
      const close: Shot = {
        target: [x, -0.25 + lift * 0.62 * (time < 3 ? 1 : 0), z],
        distance: 6.4,
        pitch: mix(1.12, 1.42, over),
        yaw: 0,
      };
      // It drifts, so a still picture never stands still
      const drift = Math.sin(((time / LOOP) * 2 - 0.3) * Math.PI) * 0.09;
      const push = smooth(LANDINGS[6], LANDINGS[6] + 1.6, time) * (1 - smooth(7.7, 8.4, time));
      return {
        target: [
          mix(whole.target[0], close.target[0], near),
          mix(whole.target[1], close.target[1], near),
          mix(whole.target[2], close.target[2], near),
        ],
        distance: mix(whole.distance, close.distance, near) * (1 - push * 0.1),
        pitch: mix(whole.pitch, close.pitch, near),
        yaw: mix(whole.yaw + drift, close.yaw, near),
      };
    },
  };
}

export type Show = ReturnType<typeof createShow>;
