// What the page does while nobody touches it: the answer is one full stop too long, everything
// comes out, and the page tips it away and starts again

import type { Mode } from './layout.ts';

export const ANSWER = "i'm fine";

/** What the story asks of the page at a moment. */
export interface Scene {
  /** How fast water wells up in the field, in cubic units a second. */
  readonly swell: number;
  /** How far the page tips forward, over its own slope. */
  readonly tip: number;
  /** How fast thin water dries, in units a second. */
  readonly dry: number;
  /** Whether to look at the field from close by, 1, or at the whole page, 0. */
  readonly near: number;
}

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
      beat(1.5, acts.loosen);
      beat(TIPS, () => acts.mode('visible'));
      beat(TIPS + 1.7, acts.sweep);
      beat(EMPTY, acts.empty);
      for (let i = 0; i < ANSWER.length; i++) {
        beat(TYPES + i * PACE, () => acts.type(ANSWER[i]!));
      }
      let swell = 0;
      if (time > 0.6 && time < 6.5) swell = 0.0034;
      if (time > EMPTY + 0.2 && time < EMPTY + 2.6) swell = 0.0095;
      const tip = time > TIPS && time < TIPS + 2.5 ? 0.55 : 0;
      const dry = time > TIPS + 0.8 && time < EMPTY + 1 ? 0.03 : 0.0014;
      if (time > LENGTH) {
        time -= LENGTH;
        told = 0;
      }
      const near = time < 1.35 || time > TYPES - 0.4 ? 1 : 0;
      return { swell, tip, dry, near };
    },
  };
}
