// What the note does with nobody at it: an eight second loop of a hat bought and returned

import type { Wish } from './sitter.ts';

export const LOOP = 8;
/** The head in near profile, as portraits sit, toward the dial. */
export const SITTING = { yaw: -1.12, pitch: 0.05, lookX: 0, lookY: 0 };

/** Where the view goes: a point from the middle of the sitter's head, on the note, and its zoom. */
interface View {
  readonly x: number;
  readonly y: number;
  readonly zoom: number;
}

/** A cue: from `at` seconds on, the sitter's wish and how close the view is. */
interface Cue extends Omit<Wish, 'wealth'> {
  readonly at: number;
  readonly view?: View;
  readonly does?: 'buy' | 'return' | 'wink' | 'rest';
}

const GLARE = { x: -0.04, y: -0.06, zoom: 1.6 };
/** Close enough to an eye that new lines are cut between the old. */
const EYE = { x: 0.35, y: 0.24, zoom: 6 };
const PROUD = { yaw: 0.16, pitch: 0.12, lookX: -0.1, lookY: -0.16 };

const CUES: readonly Cue[] = [
  { at: 0, ...SITTING },
  // The eye finds you first, then the head comes round
  { at: 0.12, ...SITTING, lookX: 0.95 },
  { at: 0.35, yaw: 0.04, pitch: 0, lookX: 0, lookY: 0 },
  // It looks up at the hat, and down at what is left
  { at: 1.3, yaw: 0.02, pitch: 0.02, lookX: -0.2, lookY: 0.5, does: 'buy' },
  { at: 1.85, yaw: -0.42, pitch: -0.08, lookX: -0.5, lookY: -0.1 },
  // The wig has dropped, and the eye it leaves turns from the dial to you
  { at: 2.7, yaw: -0.3, pitch: -0.1, lookX: -0.55, lookY: -0.05, view: GLARE },
  { at: 3.25, yaw: -0.26, pitch: -0.1, lookX: 0.26, lookY: 0.1, view: GLARE },
  { at: 4.3, yaw: -0.26, pitch: -0.1, lookX: 0.26, lookY: 0.1 },
  { at: 4.6, yaw: -0.1, pitch: 0.02, lookX: 0, lookY: 0, does: 'return' },
  { at: 4.9, ...PROUD },
  { at: 5.65, ...PROUD, view: EYE },
  { at: 6.15, ...PROUD, lookX: -0.26, view: EYE },
  { at: 6.5, ...PROUD },
  { at: 6.8, ...PROUD, does: 'wink' },
  { at: 7.25, ...SITTING, does: 'rest' },
];

export function createIdle() {
  let time = 0;
  let cue = 0;

  return {
    /** Starts the loop from its first cue. */
    restart() {
      time = 0;
      cue = 0;
    },

    /** Moves on by `dt` and returns the cue it is at, with `fresh` true on the frame it begins. */
    update(dt: number) {
      time += dt;
      let fresh = false;
      if (time >= LOOP) {
        time -= LOOP;
        cue = 0;
        fresh = true;
      }
      const next = CUES[cue + 1];
      if (next && time >= next.at) {
        cue++;
        fresh = true;
      }
      return { ...CUES[cue]!, fresh };
    },
  };
}
