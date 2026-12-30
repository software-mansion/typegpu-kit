// The battery's charge, its plug and the pointer, on the CPU, with the day that runs when nobody
// touches anything

import { chargeAlong, clamp, smooth } from './day.ts';
import { HELD } from './flock.ts';

export type Cue = 'grab' | 'clunk' | 'pull' | 'dawn' | 'empty' | 'curtain';

/** The plug's middle in the room: at rest on the table, and pushed home on the terminal. */
export const REST = [2.9, 0.36, 0.62] as const;
export const HOME = [2.3, 1.13, 0] as const;
/** Units from home where the terminal starts to pull, and where the plug lets go again. */
const PULL = 0.75;
const LOOSE = 0.42;
/** Per cent a second by charge, so noon passes quickly and dusk takes its time. */
const DRAIN = [
  [0, 1.7],
  [2, 2.1],
  [6, 3.6],
  [12, 5],
  [21, 6],
  [33, 10],
  [50, 20],
  [100, 38],
] as const;
/** The charge that is warned about, and the charge the picture opens on. */
const WARNING = 20;
export const START = 11;
/** Seconds at 1% before the plug comes, of the plug's way in, at 100%, and after a touch. */
export const BREATH = 3.1;
const APPROACH = 1.15;
const NOON = 1.3;
const PATIENCE = 3.5;
/** Steps a second of the springs, which a slow frame divides into. */
const RATE = 240;
/** Seconds from empty to full. */
const DAWN = 2.7;

function drainAt(charge: number): number {
  for (let i = 1; i < DRAIN.length; i++) {
    const [x1, y1] = DRAIN[i]!;
    if (charge > x1) continue;
    const [x0, y0] = DRAIN[i - 1]!;
    return y0 + ((y1 - y0) * (charge - x0)) / (x1 - x0);
  }
  return DRAIN.at(-1)![1];
}

export type Story = ReturnType<typeof createStory>;

export function createStory(say: (cue: Cue) => void) {
  const plug = [...REST] as [number, number, number];
  const speed = [0, 0, 0];
  let charge = 100;
  /** Seconds left of the warning, while the charge stands still. */
  let warning = 0;
  let plugged = false;
  let held: 'sun' | 'plug' | undefined;
  /** Where the hand holds the plug, on the battery's plane. */
  const hand = [0, 0];
  /** Let go close enough for the terminal to take the plug. */
  let homing = false;
  let quiet = PATIENCE;
  let empty = 0;
  let full = 0;
  /** Seconds into the plug's own way in, or -1. */
  let coming = -1;
  /** Seconds since the plug went in, and of charging `from` a charge. */
  let since = 100;
  let climb = 0;
  let from = 1;
  /** The battery's shove to the side, on a spring. */
  let shove = 0;
  let shoving = 0;

  /** How far from home the hand is. */
  const away = () => Math.hypot(hand[0]! - HOME[0], hand[1]! - HOME[1]);
  const connect = () => {
    plugged = true;
    since = 0;
    climb = 0;
    full = 0;
    from = charge;
    coming = -1;
    homing = false;
    shoving = -1.5;
    say('clunk');
    say('dawn');
  };
  const release = () => {
    plugged = false;
    full = 0;
    empty = 0;
    say('pull');
  };

  const spring = (to: readonly number[], stiffness: number, dt: number) => {
    const damping = 2 * Math.sqrt(stiffness) * 0.82;
    const steps = Math.ceil(dt * RATE);
    for (let k = 0; k < steps; k++) {
      for (let i = 0; i < 3; i++) {
        speed[i]! += (((to[i]! - plug[i]!) * stiffness - speed[i]! * damping) * dt) / steps;
        plug[i]! += (speed[i]! * dt) / steps;
      }
    }
  };

  return {
    plug: plug as readonly number[],
    get charge() {
      return charge;
    },
    get plugged() {
      return plugged;
    },
    get since() {
      return since;
    },
    /** Seconds spent at 1%. */
    get empty() {
      return empty;
    },
    get coming() {
      return coming >= 0 || held === 'plug';
    },
    /** The plug's own way in, from 0 to 1. */
    get approach() {
      return coming < 0 ? 0 : clamp(coming / APPROACH, 0, 1);
    },
    get shove() {
      return shove;
    },
    get held() {
      return held;
    },

    grabPlug(x: number, y: number) {
      held = 'plug';
      coming = -1;
      hand[0] = x;
      hand[1] = y;
      say('grab');
    },
    /** Moves the sun to `along` the picture, from 0 to 1. */
    grabSun(along: number) {
      held = 'sun';
      charge = chargeAlong(along);
      warning = 0;
      coming = -1;
      empty = 0;
    },
    drag(x: number, y: number, along: number) {
      if (held === 'sun') charge = chargeAlong(along);
      hand[0] = x;
      hand[1] = y;
    },
    drop() {
      // Charging goes on from where the sun was let go
      if (held === 'sun') [from, climb] = [charge, 0];
      homing = held === 'plug' && !plugged && away() < PULL;
      held = undefined;
      quiet = 0;
    },

    update(dt: number) {
      const step = Math.min(dt, 1 / 30);
      since += dt;
      quiet = held ? 0 : quiet + dt;

      if (held !== 'sun') {
        if (plugged) {
          climb += dt;
          const t = smooth(0.12, DAWN, climb);
          charge = Math.max(charge, from + (100 - from) * t);
        } else if (warning > 0) warning -= dt;
        else {
          const next = Math.max(1, charge - drainAt(charge) * dt);
          const warned = charge > WARNING && next <= WARNING;
          if (warned) warning = HELD;
          charge = warned ? WARNING : next;
        }
      }
      if (charge > 1 || plugged) empty = 0;
      else {
        if (empty === 0) say('empty');
        empty += dt;
      }
      full = plugged && charge >= 99.9 ? full + dt : 0;

      if (held === 'plug') {
        if (plugged && away() > LOOSE) release();
        // The terminal pulls the plug out of the hand as it comes near
        const near = plugged ? 1 : smooth(PULL, 0.42, away());
        const to = [
          hand[0]! + (HOME[0] - hand[0]!) * near,
          Math.max(hand[1]! + (HOME[1] - hand[1]!) * near, REST[1]),
          0.35 * (1 - near),
        ];
        to[0] = Math.max(to[0]!, HOME[0]);
        spring(to, plugged ? 900 : 260, step);
        if (!plugged && Math.hypot(plug[0] - HOME[0], plug[1] - HOME[1]) < 0.07) connect();
      } else if (plugged) {
        spring(HOME, 900, step);
        if (full > NOON && quiet > PATIENCE) release();
      } else if (homing) {
        spring(HOME, 320, step);
        if (Math.hypot(plug[0] - HOME[0], plug[1] - HOME[1]) < 0.05) connect();
      } else if (coming >= 0) {
        coming += dt;
        const t = clamp(coming / APPROACH, 0, 1);
        const lift = smooth(0, 0.55, t);
        const push = smooth(0.5, 1, t) ** 1.6;
        const back = REST[0] + 0.12;
        for (let i = 0; i < 3; i++) speed[i] = 0;
        plug[0] = back + (HOME[0] - back) * push;
        plug[1] = REST[1] + (HOME[1] - REST[1]) * lift;
        plug[2] = REST[2] + (HOME[2] - REST[2]) * lift;
        if (t >= 1) connect();
      } else {
        spring(REST, 60, step);
        if (empty > BREATH && quiet > PATIENCE) coming = 0;
      }

      const steps = Math.ceil(step * RATE);
      for (let k = 0; k < steps; k++) {
        shoving += ((-shove * 420 - shoving * 17) * step) / steps;
        shove += (shoving * step) / steps;
      }
    },
  };
}
