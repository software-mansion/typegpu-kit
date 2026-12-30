import { d } from 'typegpu';
import { APPS, DOTS, hitOf, POST, type BoardPlan } from './board.ts';
import type { Life } from './life.ts';
import type { Sounds } from './audio.ts';

/** Seconds into the first act at which the full badge bursts, and the others follow. */
const BURST = 0.5;
const FOLLOW = 0.85;
/** Seconds the dots live before the matrix changes and before the phone reads itself, untouched. */
const CHANGE = 9;
const LIVE = 17;
/** Seconds the colony's dots live before they all go home, and the seconds that takes. */
const AGAIN = 9;
const HOME = 1.6;
/** Seconds without a touch before the story goes on. */
const PATIENCE = 7;
/** How fast the wave that reads spreads, and the most seconds it takes on a tall screen. */
const WAVE = 1.15;
const CROSSING = 0.95;
/** Seconds the last dot waits, and between two divisions at first and at last. */
const WAIT = 1;
const DIVIDE = [0.15, 0.05] as const;
/** Seconds the giant looks at the reader before it bursts. */
const STARE = 1.4;
/** When the last dot blinks, before it divides, and for how long. */
const NERVOUS = 0.76;
const BLINK = 0.15;

/** Seconds a called badge pulls. */
const CALL = 1.5;
/** Seconds a tap's ring spreads. */
const RING = 0.6;
/** Share of the held dots that leave a badge each second. */
const RUSH = 7;
/** The same for the few in the small badges. */
const STRAGGLE = 12;
/** The pull of a finger that drags, and of one that only hovers. */
const DRAG = 11;
const HOVER = 3.5;

type Act = 'full' | 'living' | 'reading' | 'alone' | 'dividing' | 'homing';

export interface StoryOptions {
  readonly life: Life;
  readonly plan: () => BoardPlan;
  readonly values: { finger: 'food' | 'fear'; energy: number };
  readonly sounds: Sounds;
  /** Turns the matrix into the next one. */
  readonly shuffle: () => void;
}

/** What happens and when: the burst, the wave, the last dot and its divisions, and the visitor. */
export function createStory({ life, plan, values, sounds, shuffle }: StoryOptions) {
  let act: Act = 'full';
  /** Seconds in this act, since the last touch, and since the scene began. */
  let time = 0;
  let idle = PATIENCE;
  let total = 0;
  let changed = false;
  let living = 1;
  /** Whether every dot is back. */
  let grownUp = false;
  /** Whether these dots descend from the last one. */
  let reborn = false;
  let nextDivision = 0;
  let parents = 0;
  const finger = { at: d.vec2f(), pull: 0, near: false };
  const tap = { at: d.vec2f(), age: RING };
  const call = { app: APPS.length, left: 0 };

  const enter = (next: Act) => {
    act = next;
    time = 0;
    changed = false;
  };
  const read = () => {
    if (act !== 'living' && act !== 'full' && !(act === 'dividing' && grownUp)) return;
    enter('reading');
    call.app = APPS.length;
    sounds.wave();
  };
  /** How far the wave goes to reach every corner, and how far it has come. */
  const reach = () => {
    const { half, button } = plan();
    return Math.hypot(half.x, half.y + button.y) + 0.1;
  };
  const crest = () => time * Math.max(WAVE, reach() / CROSSING);
  const at = (x: number, y: number) => {
    const { half } = plan();
    return d.vec2f((x * 2 - 1) * half.x, (y * 2 - 1) * half.y);
  };

  const gather = () => {
    enter('homing');
    call.app = APPS.length;
    sounds.call();
  };

  /** The chance that a held dot leaves its badge within `dt` seconds. */
  const leavingOf = (app: number, dt: number) => {
    if (app === call.app || act === 'homing') return 0;
    if (act === 'full') {
      if (app === POST) return time > BURST ? 1 - Math.exp(-dt * RUSH) : 0;
      return time > FOLLOW + (app % 5) * 0.05 ? 1 - Math.exp(-dt * STRAGGLE) : 0;
    }
    return 1 - Math.exp(-dt * RUSH);
  };

  return {
    read,

    /** What the eyes look at: the wave's source, the visitor's finger, or nothing. */
    get finger() {
      if (act === 'reading') return plan().button;
      return finger.near ? finger.at : undefined;
    },

    /** A fingertip that drags, and the ring of the last tap, from 0 to 1. */
    get touch() {
      return {
        finger: d.vec3f(finger.at, finger.pull === DRAG ? 1 : 0),
        ring: d.vec3f(tap.at, Math.min(1, tap.age / RING)),
      };
    },
    /** How far the last dot's lids are down. */
    get nerves() {
      if (act !== 'alone') return 0;
      const since = time - NERVOUS;
      return since > 0 && since < BLINK ? Math.sin((since / BLINK) * Math.PI) : 0;
    },

    /** A badge's twitch: before the burst, and while it swallows what it called. */
    twitchOf(app: number) {
      if (app === call.app && call.app < APPS.length) {
        return { turn: Math.sin(total * 46) * 0.05, swell: 0.3 };
      }
      if (act === 'homing' && app === POST) {
        return { turn: Math.sin(total * 52) * 0.06, swell: 0.5 * Math.min(1, time / HOME) };
      }
      if (act !== 'full' || app !== POST || time > BURST + 0.7) return { turn: 0, swell: 0 };
      const nerve = time < BURST ? Math.max(0, time - 0.08) / BURST : 0;
      return { turn: Math.sin(time * 62) * 0.15 * nerve, swell: 0.55 * nerve * nerve };
    },

    move(x: number, y: number) {
      Object.assign(finger, { at: at(x, y), pull: HOVER, near: true });
    },
    leave() {
      Object.assign(finger, { pull: 0, near: false });
    },
    drag(x: number, y: number) {
      idle = 0;
      Object.assign(finger, { at: at(x, y), pull: DRAG, near: true });
    },
    end() {
      Object.assign(finger, { pull: 0, near: false });
    },
    press(x: number, y: number) {
      idle = 0;
      Object.assign(tap, { at: at(x, y), age: 0 });
      const hit = hitOf(plan(), tap.at);
      if (hit === 'button') read();
      else if (hit === POST && (act === 'living' || (act === 'dividing' && grownUp))) gather();
      else if (hit !== undefined && act === 'living') {
        Object.assign(call, { app: hit, left: CALL });
        sounds.call();
      } else sounds.tap();
    },

    /** Advances the story and tells the dots. Returns whether they divide this frame. */
    update(dt: number): boolean {
      time += dt;
      idle += dt;
      total += dt;
      tap.age += dt;
      let births = false;

      if (act === 'full') {
        if (time - dt <= BURST && time > BURST) sounds.burst();
        if (time > 2.2) {
          enter('living');
          reborn = false;
        }
      } else if (act === 'living') {
        if (reborn && time > AGAIN && idle > PATIENCE) gather();
        else if (!changed && time > CHANGE && idle > PATIENCE) {
          changed = true;
          shuffle();
        }
        if (!reborn && time > LIVE && idle > PATIENCE) read();
      } else if (act === 'reading') {
        if (crest() > reach()) {
          enter('alone');
          living = 1;
        }
      } else if (act === 'alone') {
        if (time > WAIT) {
          enter('dividing');
          grownUp = false;
          nextDivision = 0.1;
          shuffle();
        }
      } else if (act === 'homing') {
        if (time > HOME + 0.1) enter('full');
      } else if (grownUp) {
        if (time > nextDivision + STARE) {
          enter('living');
          reborn = true;
          sounds.burst();
        }
      } else if (time > nextDivision) {
        parents = living;
        living = Math.min(living * 2, DOTS);
        births = true;
        const grown = Math.log2(living) / Math.log2(DOTS);
        nextDivision += DIVIDE[0] + (DIVIDE[1] - DIVIDE[0]) * grown;
        sounds.divide(grown);
        if (living >= DOTS) grownUp = true;
      }

      if (call.app < APPS.length) {
        call.left -= dt;
        if (call.left < 0) {
          call.app = APPS.length;
          sounds.burst();
        }
      }

      const { button } = plan();
      const sign = values.finger === 'food' ? 1 : -2.2;
      life.will.write({
        finger: finger.at,
        pull: finger.pull * sign,
        calling: call.app,
        leaving: [0, 4, 8, 12].map((app) =>
          d.vec4f(
            leavingOf(app, dt),
            leavingOf(app + 1, dt),
            leavingOf(app + 2, dt),
            leavingOf(app + 3, dt),
          ),
        ),
        wave: button,
        radius: act === 'reading' ? crest() : 0,
        reading: act === 'reading' ? 1 : 0,
        parents,
        living,
        alone: act === 'alone' ? 1 : 0,
        colony: act === 'dividing' ? 1 : 0,
        homing: act !== 'homing' ? 0 : time > HOME ? 2 : 1,
        scatter: act === 'living' && reborn && time === 0 ? 1 : 0,
        energy: values.energy,
        elapsed: dt,
        tick: (total * 61.7) % 977,
      });
      return births;
    },
  };
}
export type Story = ReturnType<typeof createStory>;
