import { d } from 'typegpu';
import { APPS, badgeOf, DOTS, hitOf, POST, type BoardPlan } from './board.ts';
import { STEP, type Life } from './life.ts';
import type { Sounds } from './audio.ts';

/** Seconds into the first act at which the full badge bursts, and the others follow. */
const BURST = 0.5;
const FOLLOW = 0.85;
/** Seconds the dots live before the matrix changes and before the phone reads itself, untouched. */
const CHANGE = 14;
const LIVE = 24;
/** Seconds without a touch before the story goes on. */
const PATIENCE = 7;
/** How fast the wave that reads spreads. */
const WAVE = 0.62;
/** Seconds the last dot waits, and between two divisions at first and at last. */
const WAIT = 2.8;
const DIVIDE = [0.36, 0.22] as const;
/** Seconds a called badge pulls, and holds what it swallowed. */
const CALL = 1.5;
const HOLD = 0.5;
/** Share of the held dots that leave a badge each second. */
const RUSH = 7;
/** The pull of a finger that drags, and of one that only hovers. */
const DRAG = 11;
const HOVER = 3.5;

type Act = 'full' | 'living' | 'reading' | 'alone' | 'dividing';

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
  let nextDivision = 0;
  let parents = 0;
  const finger = { at: d.vec2f(), pull: 0, near: false };
  const call = { app: APPS.length, left: 0, hold: 0 };

  const enter = (next: Act) => {
    act = next;
    time = 0;
    changed = false;
  };
  const read = () => {
    if (act !== 'living' && act !== 'full') return;
    enter('reading');
    sounds.wave();
  };
  const at = (x: number, y: number) => {
    const { half } = plan();
    return d.vec2f((x * 2 - 1) * half.x, (y * 2 - 1) * half.y);
  };

  const leavingOf = (app: number) => {
    if (app === call.app) return 0;
    if (act === 'full') {
      if (app === POST) return time > BURST ? 1 - Math.exp(-STEP * RUSH) : 0;
      return time > FOLLOW + (app % 5) * 0.05 ? 0.1 : 0;
    }
    return 1 - Math.exp(-STEP * RUSH);
  };

  return {
    read,

    /** Where the visitor looks, or none. */
    get finger() {
      return finger.near ? finger.at : undefined;
    },
    get alone() {
      return act === 'alone';
    },

    /** A badge's twitch: before the burst, and while it swallows what it called. */
    twitchOf(app: number) {
      if (app === call.app && call.app < APPS.length) {
        return { turn: Math.sin(total * 46) * 0.05, swell: 0.3 };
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
      finger.pull = 0;
    },
    press(x: number, y: number) {
      idle = 0;
      const hit = hitOf(plan(), at(x, y));
      if (hit === 'button') read();
      else if (hit !== undefined && act === 'living') {
        Object.assign(call, { app: hit, left: CALL, hold: HOLD });
        sounds.call();
      } else sounds.tap();
    },

    /** Advances the story and tells the dots. Returns whether they divide this frame. */
    update(dt: number): boolean {
      time += dt;
      idle += dt;
      total += dt;
      let births = false;

      if (act === 'full') {
        if (time - dt <= BURST && time > BURST) sounds.burst();
        if (time > 2.2) enter('living');
      } else if (act === 'living') {
        if (!changed && time > CHANGE && idle > PATIENCE) {
          changed = true;
          shuffle();
        }
        if (time > LIVE && idle > PATIENCE) read();
      } else if (act === 'reading') {
        const { half, button } = plan();
        if (time * WAVE > Math.hypot(half.x, half.y + button.y) + 0.1) enter('alone');
      } else if (act === 'alone') {
        if (time > WAIT) {
          enter('dividing');
          living = 1;
          grownUp = false;
          nextDivision = 0.1;
          shuffle();
        }
      } else if (grownUp) {
        if (time > nextDivision + 0.5) enter('living');
      } else if (time > nextDivision) {
        parents = living;
        living = Math.min(living * 2, DOTS);
        births = true;
        const grown = Math.log2(living) / Math.log2(DOTS);
        nextDivision = time + DIVIDE[0] + (DIVIDE[1] - DIVIDE[0]) * grown;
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
          d.vec4f(leavingOf(app), leavingOf(app + 1), leavingOf(app + 2), leavingOf(app + 3)),
        ),
        wave: button,
        radius: act === 'reading' ? time * WAVE : 0,
        reading: act === 'reading' ? 1 : 0,
        parents,
        living,
        alone: act === 'alone' ? 1 : 0,
        colony: act === 'dividing' ? 1 : 0,
        energy: values.energy,
        tick: (total * 61.7) % 977,
      });
      return births;
    },

    /** The radius of the wave that reads, or 0. */
    get radius() {
      return act === 'reading' ? time * WAVE : 0;
    },
    badge: (app: number) => badgeOf(plan(), app),
  };
}
export type Story = ReturnType<typeof createStory>;
