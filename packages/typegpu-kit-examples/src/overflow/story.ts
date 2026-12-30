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
}

/** When the water breaks over the rim, and when the engraving is full. */
const BREAKS = 2;
const FULL = 5.8;
/** When the page tips everything away, in seconds. */
export const TIPS = 11;
const EMPTY = 14;
const TYPES = 15.1;
const PACE = 0.13;
const LENGTH = 17.6;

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
    get time() {
      return time;
    },
    from(at: number) {
      time = at;
      told = at;
    },
    update(dt: number): Scene {
      time += dt;
      beat(0.3, () => acts.type('.'));
      beat(BREAKS + 0.1, acts.loosen);
      beat(TIPS, () => acts.mode('visible'));
      beat(TIPS + 1.7, acts.sweep);
      beat(EMPTY, acts.empty);
      for (let i = 0; i < ANSWER.length; i++) {
        beat(TYPES + i * PACE, () => acts.type(ANSWER[i]!));
      }
      let swell = 0;
      if (time > 0.6 && time < BREAKS) swell = 0.0028;
      if (time > BREAKS && time < FULL) swell = 0.0056;
      if (time > EMPTY + 0.2 && time < EMPTY + 2.6) swell = 0.0095;
      const tip = time > TIPS && time < TIPS + 2.5 ? 0.55 : 0;
      let dry = time > FULL ? 0.0032 : 0.0014;
      if (time > TIPS + 0.8) dry = 0.045;
      if (time > EMPTY + 1) dry = 0.0014;
      const grip = time < BREAKS ? 5 : 1;
      if (time > LENGTH) {
        time -= LENGTH;
        told = 0;
      }
      const near = time < BREAKS + 0.25 || time > LENGTH - 1.3 ? 1 : 0;
      return { swell, tip, dry, near, grip };
    },
  };
}
