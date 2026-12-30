// What a finger does: it pushes a ball into a key, pulls the fabric back like a sling and lets go

import { CALLING, type Dial } from './dial.ts';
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
  let held:
    | {
        ball: number;
        key: number;
        from: Point;
        x: number;
        z: number;
        /** Seconds it has been held: of the toy's time, and of the finger's. */
        since: number;
        long: number;
        /** Whether the press caught it in the air, which has typed its digit already. */
        caught: boolean;
      }
    | undefined;
  let releasing = false;
  let moon = 0;
  /** Seconds since anything was touched. */
  let quiet = 0;
  let turn = 0;

  /** The ball that rests on `key` or is on its way there, else one that is away, else the next. */
  const pick = (key: number) => {
    let away = -1;
    for (let ball = 0; ball < BALLS; ball++) {
      const seen = flock.at(ball);
      if (seen && (seen.riding ? seen.key : seen.goal) === key) return ball;
      if (away < 0 && flock.isAway(ball)) away = ball;
    }
    if (away >= 0 && away < MOST) return away;
    turn = (turn + 1) % MOST;
    return turn;
  };

  /** Where the finger's pull holds the ball, and the key it is aimed at, or -1 for none. */
  const aimOf = (layout: Layout) => {
    const { key, from, x, z } = held!;
    const { x: kx, z: kz, radius } = layout.keys[key]!;
    // The pull counts from where the finger came down, so a tap beside the middle aims nowhere
    const dx = x - from[0];
    const dz = z - from[2];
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
    return { at, goal, share, seconds: 0.5 + share * 0.24 };
  };

  const release = (layout: Layout, tick: number) => {
    if (!held) return;
    const { goal, seconds } = aimOf(layout);
    const landings = flock.at(held.ball)?.landings ?? 0;
    if (goal >= 0) {
      flock.order(held.ball, landings, 'key', goal, tick + ticksIn(seconds));
    } else if (held.long > LONG) {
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
      const seen = flock.at(ball);
      // Caught on its way down, a ball counts as landed, so quick taps on a key all type
      const caught = seen?.riding === false && seen.goal === key;
      if (!caught && !(seen?.riding && seen.key === key)) {
        const { x: kx, z: kz } = layout.keys[key]!;
        flock.place(ball, [kx, 0.5, kz]);
      }
      flock.forget(ball);
      held = { ball, key, from: [x, 0, z], x, z, since: 0, long: 0, caught };
      releasing = false;
      if (caught) dial.hit(key, 0.6);
      else dial.press(key);
    },
    /** Moves the finger, given where it is and where it came down as the camera sees both now. */
    move(x: number, z: number, from: Point) {
      if (!held || releasing) return;
      held.from = from;
      held.x = x;
      held.z = z;
      quiet = 0;
    },
    end() {
      releasing = true;
    },
    /** Lets go of everything and puts every ball away. */
    stop() {
      held = undefined;
      moon = 0;
      flock.clear();
    },

    /** Where a pulled ball would fly: from, to and the seconds it takes. */
    aimed(layout: Layout) {
      if (!held) return undefined;
      const { goal, seconds } = aimOf(layout);
      const to = layout.keys[goal];
      const own = layout.keys[held.key]!;
      return to && { from: [own.x, 0, own.z] as Point, to: [to.x, 0, to.z] as Point, seconds };
    },

    /** Whether a landing is of the ball the finger has just caught, and so typed already. */
    caught: ({ ball }: Landing) => held?.caught === true && held.ball === ball,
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

    /** Moves on by `dt` seconds of the toy's time, `real` of them for the player. */
    update(dt: number, real: number, layout: Layout, tick: number) {
      moon = Math.max(moon - dt, 0);
      if (!held) {
        quiet += real;
        return;
      }
      held.since += dt;
      held.long += real;
      const { at, goal } = aimOf(layout);
      flock.hold(held.ball, at);
      if (goal >= 0) {
        dial.light(goal, 3);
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
      return call !== undefined && call > CALLING.loud && call < CALLING.loud + 0.1;
    },
  };
}

export type Play = ReturnType<typeof createPlay>;
