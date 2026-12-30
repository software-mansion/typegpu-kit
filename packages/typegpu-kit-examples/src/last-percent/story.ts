// The battery's charge, its plug and the pointer, on the CPU, with the day that runs when nobody
// touches anything

import { chargeAlong, clamp, smooth } from './day.ts';
import { BURST, GATHER, HELD } from './flock.ts';

export type Cue = 'grab' | 'clunk' | 'pull' | 'dawn' | 'empty' | 'curtain' | 'out' | 'burst';

/** The plug's middle in the room: at rest on the table, and pushed home on the terminal. */
export const REST = [2.68, 0.47, 0.62] as const;
export const HOME = [2.3, 1.13, 0] as const;
/** Units from home where the terminal starts to pull, and where the plug lets go again. */
const PULL = 0.75;
const LOOSE = 0.42;
/** Per cent a second by charge, so noon passes quickly and dusk takes its time. */
const DRAIN = [
  [0, 2.1],
  [2, 2.6],
  [6, 4.4],
  [12, 6.2],
  [21, 8],
  [33, 11],
  [50, 23],
  [100, 46],
] as const;
/** The charge that is warned about, and the charge the picture opens on. */
const WARNING = 20;
/** The charge that sends for the birds, who need `GATHER` seconds before it is 20. */
const SENT = 33;
export const START = WARNING;
/** Seconds at 1% before the plug comes, of the plug's way in, at 100%, and after a touch. */
export const BREATH = 2.9;
const APPROACH = 1.15;
const NOON = 1;
const PATIENCE = 3.5;
/** How far into the plug's way in the lamp goes out. */
export const LAMP_OUT = 0.26;
/** Steps a second of the springs, which a slow frame divides into. */
const RATE = 240;
/** Seconds from empty to full. */
const DAWN = 3.2;
/** Seconds of charging before the sun moves, in which the window comes back on. */
const WAKE = 0.6;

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
  /** Seconds into the birds' flight, or -1. */
  let flight = -1;
  let plugged = false;
  let held: 'sun' | 'plug' | undefined;
  /** Where the hand holds the plug, on the battery's plane. */
  const hand = [0, 0];
  /** From the pointer to the plug's middle, as it was grabbed. */
  const grip = [0, 0];
  /** Let go close enough for the terminal to take the plug. */
  let homing = false;
  /** Pulled off, until the hand has left the terminal's reach. */
  let torn = false;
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
  /** Lets the birds go: they burst if they spelled the word, and never came if not. */
  const dismiss = () => {
    warning = 0;
    if (flight < GATHER + HELD) flight = flight < GATHER ? -1 : GATHER + HELD;
  };
  const connect = () => {
    dismiss();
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
    torn = true;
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
    /** Seconds since the birds set out, or below 0. */
    get flight() {
      return flight;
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
      grip[0] = plug[0] - x;
      grip[1] = plug[1] - y;
      hand[0] = plug[0];
      hand[1] = plug[1];
      say('grab');
    },
    /** Moves the sun to `along` the picture, from 0 to 1. */
    grabSun(along: number) {
      held = 'sun';
      charge = chargeAlong(along);
      dismiss();
      coming = -1;
      if (charge > 1) empty = 0;
    },
    drag(x: number, y: number, along: number) {
      if (held === 'sun') charge = chargeAlong(along);
      hand[0] = x + grip[0]!;
      hand[1] = y + grip[1]!;
    },
    drop() {
      // Charging goes on from where the sun was let go
      if (held === 'sun') [from, climb] = [charge, 0];
      homing = held === 'plug' && !plugged && !torn && away() < PULL;
      held = undefined;
      quiet = 0;
    },

    update(dt: number) {
      since += dt;
      if (flight >= 0) {
        flight = warning > 0 ? GATHER + HELD - warning : flight + dt;
        if (flight > GATHER + HELD + BURST) flight = -1;
      }
      quiet = held ? 0 : quiet + dt;

      if (held !== 'sun') {
        if (plugged) {
          climb += dt;
          const t = smooth(WAKE, DAWN, climb);
          charge = Math.max(charge, from + (100 - from) * t);
        } else if (warning > 0) {
          warning -= dt;
          if (warning <= 0) say('burst');
        } else {
          const next = Math.max(1, charge - drainAt(charge) * dt);
          const warned = flight >= 0 && charge > WARNING && next <= WARNING;
          if (charge > SENT && next <= SENT) flight = 0;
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
        if (away() > PULL) torn = false;
        // The terminal pulls the plug out of the hand as it comes near
        const near = plugged ? 1 : torn ? 0 : smooth(PULL, 0.42, away());
        const to = [
          hand[0]! + (HOME[0] - hand[0]!) * near,
          Math.max(hand[1]! + (HOME[1] - hand[1]!) * near, REST[1]),
          0.35 * (1 - near),
        ];
        to[0] = Math.max(to[0]!, HOME[0]);
        spring(to, plugged ? 900 : 260, dt);
        if (!plugged && !torn && Math.hypot(plug[0] - HOME[0], plug[1] - HOME[1]) < 0.07) connect();
      } else if (plugged) {
        spring(HOME, 900, dt);
        if (full > NOON && quiet > PATIENCE) release();
        torn = false;
      } else if (homing) {
        spring(HOME, 320, dt);
        if (Math.hypot(plug[0] - HOME[0], plug[1] - HOME[1]) < 0.05) connect();
      } else if (coming >= 0) {
        const before = coming / APPROACH;
        coming += dt;
        const t = clamp(coming / APPROACH, 0, 1);
        if (before < LAMP_OUT && t >= LAMP_OUT) say('out');
        const lift = smooth(0, 0.55, t);
        const push = smooth(0.5, 1, t) ** 1.6;
        const back = REST[0] + 0.12;
        for (let i = 0; i < 3; i++) speed[i] = 0;
        plug[0] = back + (HOME[0] - back) * push;
        plug[1] = REST[1] + (HOME[1] - REST[1]) * lift;
        plug[2] = REST[2] + (HOME[2] - REST[2]) * lift;
        if (t >= 1) connect();
      } else {
        spring(REST, 60, dt);
        if (empty > BREATH && quiet > PATIENCE) coming = 0;
      }

      const steps = Math.ceil(dt * RATE);
      for (let k = 0; k < steps; k++) {
        shoving += ((-shove * 420 - shoving * 17) * dt) / steps;
        shove += (shoving * dt) / steps;
      }
    },
  };
}
