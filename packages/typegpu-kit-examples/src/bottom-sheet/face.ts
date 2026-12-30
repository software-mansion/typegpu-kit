// The ghost's embroidered face, which eases from one look to the next

import { clock } from '@typegpu/kit';

/** How the face looks. Eyes run from 0, shut, to 1. */
export interface Look {
  left: number;
  right: number;
  /** How far the lower lids rise, from 0 to 1, as in a grin. */
  glee: number;
  /** Which way the eyes look, each axis from -1 to 1. */
  gaze: [number, number];
  /** The handle's bend into a smile, below 0 for a frown, and how far it rounds into an o. */
  smile: number;
  gasp: number;
}

const PLAIN: Look = { left: 0, right: 0, glee: 0, gaze: [0, 0], smile: 0, gasp: 0 };
/** Awake, it smiles just enough to keep its mouth level over the curve of its head. */
const AWAKE: Look = { ...PLAIN, left: 1, right: 1, smile: 0.35 };

export function createFace() {
  const look: Look = { ...PLAIN, gaze: [0, 0] };
  let wanted: Look = PLAIN;
  return {
    /** The look now. */
    look,
    /** Which way it means to look. */
    get gaze() {
      return wanted.gaze;
    },
    /** Sets the look, from an awake one. */
    feel(change: Partial<Look> = {}) {
      wanted = { ...AWAKE, ...change };
    },
    /** Leaves only the handle of a sheet. */
    blank() {
      wanted = PLAIN;
    },
    step(dt: number) {
      const quick = clock.ease(dt, 14);
      for (const key of ['left', 'right', 'glee', 'smile', 'gasp'] as const) {
        look[key] += (wanted[key] - look[key]) * quick;
      }
      for (const k of [0, 1]) look.gaze[k] += (wanted.gaze[k] - look.gaze[k]) * quick;
    },
  };
}
