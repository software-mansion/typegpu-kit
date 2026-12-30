// What the note does with nobody at it: an eight second loop of a hat bought and returned

import type { Wish } from './sitter.ts';

export const LOOP = 8;
/** The head in near profile, as portraits sit, toward the dial. */
export const SITTING = { yaw: -1.12, pitch: 0.05, lookX: 0, lookY: 0 };

/** A cue: from `at` seconds on, the sitter's wish and how close the view is. */
interface Cue extends Omit<Wish, 'wealth'> {
  readonly at: number;
  readonly close?: boolean;
  readonly does?: 'buy' | 'return' | 'rest';
}

const CUES: readonly Cue[] = [
  { at: 0, ...SITTING },
  // The eye finds you first, then the head comes round
  { at: 0.25, ...SITTING, lookX: 0.95 },
  { at: 0.55, yaw: 0.04, pitch: 0, lookX: 0, lookY: 0 },
  { at: 1.55, yaw: 0.04, pitch: 0, lookX: 0, lookY: 0, does: 'buy' },
  { at: 1.75, yaw: -0.42, pitch: -0.08, lookX: -0.5, lookY: -0.1 },
  // The wig drops, and the eye it leaves turns from the dial to you
  { at: 2.45, yaw: -0.3, pitch: -0.1, lookX: -0.55, lookY: -0.05, close: true },
  { at: 3.15, yaw: -0.26, pitch: -0.1, lookX: 0.26, lookY: 0.1, close: true },
  { at: 4.4, yaw: -0.26, pitch: -0.1, lookX: 0.26, lookY: 0.1 },
  { at: 5, yaw: -0.1, pitch: 0.02, lookX: 0, lookY: 0, does: 'return' },
  { at: 5.3, yaw: 0.16, pitch: 0.12, lookX: -0.1, lookY: -0.16 },
  { at: 7, ...SITTING, does: 'rest' },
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
