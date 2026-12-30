// The room every picture stands in, x right, y up and z out of the paper, and what times them

import type { Pen } from './pen.ts';

/** Height of the stage's floor, and how far back its wall stands, in paper widths. */
export const FLOOR = -0.33;
export const BACK = 0.62;

const { max, min, floor } = Math;

export const smooth = (t: number) => {
  const s = min(max(t, 0), 1);
  return s * s * (3 - 2 * s);
};
/** 0 to 1 and round again, `rate` times a second. */
export const cycle = (seconds: number, rate: number, offset = 0) => {
  const at = seconds * rate + offset;
  return at - floor(at);
};

/** What a picture sees of the world. */
export interface Mood {
  /** Seconds since its print was done. Its room opens half a second in. */
  readonly time: number;
  /** Where the eye or the pointer is, from -1 to 1. */
  readonly look: readonly [number, number];
  /** How hard the paper is pulled, from 0 to 1 as it tears. */
  readonly pull: number;
  /** Seconds since it was torn off, which does the task, and 0 before. */
  readonly done: number;
  /** How far loose things trail behind the paper's moves to the right, from -1 to 1. */
  readonly sway: number;
}

export type Draw = (pen: Pen, mood: Mood) => void;

/** The room itself: a step up from the paper, a floor and a wall. */
export function stage(pen: Pen, tone: number) {
  pen.apart(() => {
    pen.move(0, FLOOR, 0).draw('stage', 1.15, 1.25, BACK, { tone, look: 'stage' });
  });
}
