// What the page does while nobody touches it: the answer is one full stop too long, everything
// comes out, and the page tips it away and starts again

import type { Mode } from './layout.ts';

export const ANSWER = "i'm fine";
/** Characters of it that stay when the others float off. */
export const KEPT = 3;

/** What the story asks of the page at a moment. */
export interface Scene {
  /** How fast water wells up in the field, in cubic units a second. */
  readonly swell: number;
  /** How far the page tips forward, over its own slope. */
  readonly tip: number;
  /** How fast thin water dries, in units a second. */
  readonly dry: number;
  /** Whether to look at the field's rim from close by, 1, or at the whole page, 0. */
  readonly near: number;
  /** How much harder than by itself the water clings to dry ground. */
  readonly grip: number;
  /** How far it hangs out over the rim's dips, in units. */
  readonly hang: number;
  /** How fast time goes: slower as the lobe gives way. */
  readonly pace: number;
}

/** When the water breaks over the rim, and when the engraving is full. */
const BREAKS = 2.2;
const FULL = 5.3;
/** When the page tips everything away, in seconds. */
export const TIPS = 11;
const EMPTY = 14;
const TYPES = 15.1;
const PACE = 0.13;
const LENGTH = 17.6;

const clamp01 = (x: number) => Math.min(Math.max(x, 0), 1);

/** Plays the story from its start, or from where a reader left the page. */
export function createStory(acts: {
  type(character: string): void;
  loosen(): void;
  sweep(): void;
  empty(): void;
  mode(to: Mode): void;
}) {
  let time = 0;
  let told = 0;
  const beat = (at: number, act: () => void) => {
    if (time < at || told >= at) return;
    told = at;
    act();
  };

  return {
    from(at: number) {
      time = at;
      told = at;
    },
    update(dt: number): Scene {
      time += dt;
      beat(0.6, () => acts.type('.'));
      beat(BREAKS + 0.05, acts.loosen);
      beat(TIPS, () => acts.mode('visible'));
      beat(TIPS + 1.7, acts.sweep);
      beat(EMPTY, acts.empty);
      for (let i = 0; i < ANSWER.length; i++) {
        beat(TYPES + i * PACE, () => acts.type(ANSWER[i]!));
      }
      let swell = 0;
      if (time > 0.9 && time < BREAKS) swell = 0.0034;
      if (time > BREAKS && time < FULL) swell = 0.0056;
      if (time > EMPTY + 0.2 && time < EMPTY + 2.6) swell = 0.0095;
      const tip = time > TIPS && time < TIPS + 2.5 ? 0.55 : 0;
      let dry = time > FULL ? 0.011 : 0.0014;
      if (time > TIPS + 0.8) dry = 0.045;
      if (time > EMPTY + 1) dry = 0.0014;
      // A lobe swells over the rim, holds, and gives way before the rest of the rim does
      const grip = 1 + 4 * Math.exp(-Math.max(time - BREAKS, 0) * 1.1);
      const swells = clamp01((time - 0.9) / 1.2);
      const hang = time < BREAKS ? 0.022 + 0.05 * swells * (2 - swells) : 9;
      const slow = clamp01((time - BREAKS + 0.2) / 0.12) * clamp01((BREAKS + 0.6 - time) / 0.25);
      const pace = 1 - 0.66 * slow;
      if (time > LENGTH) {
        time -= LENGTH;
        told = 0;
      }
      const near = time > 0.75 && time < BREAKS + 0.35 ? 1 : 0;
      return { swell, tip, dry, near, grip, hang, pace };
    },
  };
}
