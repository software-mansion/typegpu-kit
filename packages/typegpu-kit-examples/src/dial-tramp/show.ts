// What plays with nobody there: one ball dials a number, somebody answers, and the crowd drops in

import type { Dial } from './dial.ts';
import { ticksIn, type Flock, type Point } from './flock.ts';
import { CALL, type Layout } from './layout.ts';
import { ANSWER, depthAt, shotAt, TURNS, type Shot } from './shots.ts';
import { RATE } from './state.ts';
import { BACK, CROWD, LANDINGS, LOOP, NUMBERS, paceAt, THROW } from './story.ts';

/** The keys as they lie, row by row, which is how the crowd's wave runs. */
const ORDER = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 11] as const;
const HERO = 0;
/** How late the GPU's report of a ball is, in seconds. */
const LAG = 0.04;
/** How high balls are dropped from, and the seconds each falls. */
const DROP = { height: 9, seconds: 0.62 };

export function createShow(flock: Flock, dial: Dial) {
  let time = 0;
  let loop = 0;
  /** The tick the loop began at. */
  let origin = 0;
  /** The first ball's landings when the loop began. */
  let start = 0;
  /** When the first ball left the call key on its way back, or not yet. */
  let left = Infinity;

  const tickAt = (seconds: number) => origin + ticksIn(seconds);
  const passed = (at: number, before: number) => before <= at && time > at;
  const hold = ({ keys }: Layout) => {
    const { x, z } = keys[5]!;
    flock.hold(HERO, [x, depthAt(time), z + 0.02]);
  };

  /** Gives the first ball its whole way at once, so it needs no answer to keep time. */
  const dialled = () => {
    const number = NUMBERS[loop % NUMBERS.length]!;
    dial.clear();
    dial.type(5);
    start = flock.at(HERO)?.landings ?? 0;
    LANDINGS.forEach((at, i) => {
      flock.order(HERO, start + i, 'key', number[i + 1] ?? CALL, tickAt(at));
    });
    flock.order(HERO, start + LANDINGS.length, 'stay');
  };

  return {
    /** How much of real time passes now. */
    get pace() {
      return paceAt(time);
    },
    /** Begins a loop with the ball held in its key, or a little before, by dropping it there. */
    begin(layout: Layout, tick: number, dropping: boolean) {
      left = Infinity;
      time = dropping ? BACK.lands - DROP.seconds : 0;
      origin = tick - ticksIn(time);
      if (dropping) {
        flock.drop(HERO, layout.keys[5]!, DROP.height, DROP.seconds);
        flock.order(HERO, 1, 'stay');
        return;
      }
      const { x, z } = layout.keys[5]!;
      flock.place(HERO, [x, 0.45, z]);
      hold(layout);
      dialled();
    },
    /** Plays on to a tick of the simulation. */
    update(tick: number, layout: Layout, viewer: Point) {
      const before = time;
      time = (tick - origin) / RATE;
      const { keys, display } = layout;
      if (time < THROW || time > BACK.lands) hold(layout);
      if (passed(THROW, before)) flock.hold(HERO);
      // It watches the viewer from the lens, and who answers from the call key
      const met = time > THROW && time < LANDINGS[0];
      if (met || (time > CROWD.all && time < BACK.lands)) flock.gaze(HERO, viewer);
      if (passed(LANDINGS[0], before)) flock.gaze(HERO);
      // It starts at the voice, turns to whose it is, and then to the viewer: what now?
      const voice: Point = [display.x - 2.5, display.y, display.z];
      if (passed(LANDINGS[6] + 0.35, before)) flock.gaze(HERO, viewer);
      if (passed(ANSWER, before)) flock.gaze(HERO, voice, true);
      if (time > TURNS && time < CROWD.first - 0.1) flock.gaze(HERO, viewer, true);

      ORDER.forEach((key, i) => {
        const ball = i + 1;
        const lands = CROWD.first + i * CROWD.gap;
        if (!passed(lands - DROP.seconds, before)) return;
        flock.drop(ball, keys[key]!, DROP.height, lands - time);
        flock.order(ball, 1, 'key', key, tickAt(CROWD.all));
        flock.order(ball, 2, 'away');
      });
      if (time > CROWD.first - DROP.seconds && time < BACK.lands) {
        for (let ball = 1; ball <= ORDER.length; ball++) flock.gaze(ball, viewer);
      }
      // The voice throws the ball off the call key, and the chord sends it back to the first
      if (passed(CROWD.first - 0.1, before)) {
        const last = start + LANDINGS.length;
        flock.gaze(HERO);
        flock.order(HERO, last, 'key', CALL, tickAt(CROWD.all - 0.98));
        flock.order(HERO, last + 1, 'key', CALL, tickAt(CROWD.all));
        flock.order(HERO, last + 2, 'key', 5, tickAt(BACK.lands));
        flock.order(HERO, last + 3, 'stay');
      }
      if (passed(CROWD.all, before)) dial.burst(loop);
      const back = time > CROWD.all + 0.1 && flock.at(HERO)?.riding === false;
      if (back && left > time) left = time - LAG;
      if (passed(BACK.lands, before)) {
        // Knocked off its way, it starts the next loop from its key all the same
        const { x, z } = keys[5]!;
        const seen = flock.at(HERO)?.position;
        if (seen && Math.hypot(seen.x - x, seen.z - z) > 1.5) flock.place(HERO, [x, 0.45, z]);
        flock.gaze(HERO);
        for (let ball = 1; ball <= ORDER.length; ball++) flock.remove(ball);
      }
      if (time >= LOOP) {
        loop++;
        time -= LOOP;
        origin += ticksIn(LOOP);
        left = Infinity;
        dialled();
      }
    },

    /** Where the camera stands, for a picture of an `aspect` that `whole` fits. */
    shot: (layout: Layout, whole: Shot, aspect: number, gravity: number) =>
      shotAt(time, loop, layout, whole, aspect, gravity, left),
  };
}

export type Show = ReturnType<typeof createShow>;
