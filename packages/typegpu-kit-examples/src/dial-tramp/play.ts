// What a finger does: it pushes a ball into a key, pulls the fabric back like a sling and lets go

import type { Dial } from './dial.ts';
import { ticksIn, type Flock, type Landing, type Point } from './flock.ts';
import { HASH, keyAt, STAR, type Layout } from './layout.ts';
import { BALLS } from './state.ts';

/** How deep a press pushes, and how much deeper a full pull goes, which leaves the ball in sight. */
const DEPTH = { press: 0.78, pull: -0.2 };
/** How far off the middle a ball can be pulled, in radii, and the pull that begins to aim. */
const PULL = { most: 0.5, aims: 0.5 };
/** Keys' widths flown for each width pulled. */
const REACH = 1.9;
/** The shortest a quick tap holds the fabric down, so that it gets there, in seconds. */
const TAP = 0.15;
/** A press held for longer flings the ball off across the keys, instead of straight up and back. */
const LONG = 0.45;
/** Seconds of moon gravity after a landing on star. */
const MOON = 7;
/** Balls of one flock: the most a player gets by splitting them. */
const MOST = 12;

/** The key nearest a point of the keys' plane. */
const keyOf = (layout: Layout, x: number, z: number) =>
  layout.keys.reduce(
    (best, key, i) => {
      const away = Math.hypot(x - key.x, z - key.z) - key.radius;
      return away < best.away ? { i, away } : best;
    },
    { i: 0, away: Infinity },
  ).i;

export function createPlay(flock: Flock, dial: Dial) {
  /** The ball under the finger, its key, and where the finger is on the plane of the keys. */
  let held: { ball: number; key: number; x: number; z: number; since: number } | undefined;
  let releasing = false;
  let moon = 0;
  /** Seconds since anything was touched. */
  let quiet = 0;
  let turn = 0;

  /** The ball that rests on `key`, else one that is away, else the next in turn. */
  const pick = (key: number) => {
    let away = -1;
    for (let ball = 0; ball < BALLS; ball++) {
      const seen = flock.at(ball);
      if (seen?.riding && seen.key === key) return ball;
      if (away < 0 && flock.isAway(ball)) away = ball;
    }
    if (away >= 0 && away < MOST) return away;
    turn = (turn + 1) % MOST;
    return turn;
  };

  /** Where the finger's pull holds the ball, and the key it is aimed at, or -1 for none. */
  const aimOf = (layout: Layout) => {
    const { key, x, z } = held!;
    const { x: kx, z: kz, radius } = layout.keys[key]!;
    const dx = x - kx;
    const dz = z - kz;
    const away = Math.hypot(dx, dz);
    const share = Math.min(away / radius, 1.6) / 1.6;
    const off = Math.min(away, PULL.most * radius) / Math.max(away, 1e-4);
    const depth = (DEPTH.press + DEPTH.pull * share) * (1 - (off * away) / radius / 4);
    const at: Point = [kx + dx * off, -depth * Math.min(radius, 1.15), kz + dz * off];
    let goal = -1;
    if (away > PULL.aims * radius) {
      goal = keyOf(layout, kx - dx * REACH, kz - dz * REACH);
      if (goal === key) goal = -1;
    }
    return { at, goal, share };
  };

  const release = (layout: Layout, tick: number) => {
    if (!held) return;
    const { goal, share } = aimOf(layout);
    const landings = flock.at(held.ball)?.landings ?? 0;
    if (goal >= 0) {
      flock.order(held.ball, landings, 'key', goal, tick + ticksIn(0.72 + share * 0.4));
    } else if (held.since > LONG) {
      flock.order(held.ball, landings, 'free');
    } else {
      // A tap tosses it up, and it types the digit as it comes down
      flock.order(held.ball, landings, 'key', held.key, tick + ticksIn(0.52));
      flock.order(held.ball, landings + 1, 'stay');
    }
    flock.gaze(held.ball);
    flock.hold(held.ball);
    held = undefined;
  };

  return {
    get quiet() {
      return quiet;
    },
    get holding() {
      return held !== undefined;
    },
    get moon() {
      return moon > 0;
    },
    /** Presses the key at a point of the keys' plane, if there is one. */
    press(layout: Layout, x: number, z: number, tick: number) {
      const key = keyAt(layout, x, z);
      if (key < 0) return;
      quiet = 0;
      if (held) release(layout, tick);
      const ball = pick(key);
      const { x: kx, z: kz } = layout.keys[key]!;
      if (!flock.at(ball)?.riding || flock.at(ball)?.key !== key) {
        flock.place(ball, [kx, 0.5, kz]);
      }
      held = { ball, key, x, z, since: 0 };
      releasing = false;
      dial.press(key);
    },
    move(x: number, z: number) {
      if (!held || releasing) return;
      held.x = x;
      held.z = z;
      quiet = 0;
    },
    end() {
      releasing = true;
    },
    stop(layout: Layout, tick: number) {
      release(layout, tick);
      moon = 0;
      for (let ball = 0; ball < BALLS; ball++) flock.remove(ball);
    },

    /** What a landing starts, beyond the digit it types. */
    landed(layout: Layout, { ball, key }: Landing) {
      if (dial.calling && key !== STAR) return;
      if (key === STAR) moon = MOON;
      if (key !== HASH) return;
      const seen = flock.at(ball);
      if (!seen) return;
      const { x, z } = layout.keys[HASH]!;
      let made = 0;
      for (let other = 0; other < MOST && made < 2; other++) {
        if (!flock.isAway(other)) continue;
        made++;
        const angle = (made === 1 ? 2.6 : 4) + Math.random() * 0.6;
        flock.place(other, [x, 0.9, z], [Math.cos(angle) * 5, 12, Math.sin(angle) * 5]);
      }
    },

    update(dt: number, layout: Layout, tick: number) {
      moon = Math.max(moon - dt, 0);
      if (!held) {
        quiet += dt;
        return;
      }
      held.since += dt;
      const { at, goal } = aimOf(layout);
      flock.hold(held.ball, at);
      if (goal >= 0) {
        dial.light(goal, 0.8);
        const { x, z } = layout.keys[goal]!;
        flock.gaze(held.ball, [x, 0.4, z]);
      } else {
        flock.gaze(held.ball);
      }
      if (releasing && held.since > TAP) release(layout, tick);
    },
    /** Every key throws at once, as when somebody answers. */
    get throwing() {
      const { call } = dial;
      return call !== undefined && call > 2.15 && call < 2.25;
    },
  };
}

export type Play = ReturnType<typeof createPlay>;
