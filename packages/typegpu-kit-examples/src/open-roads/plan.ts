// The plan: a word a cell that tells the solver what to make of it, from the lowest bit:
//
// - 0 to 3: the sides a road must cross there while `PINNED` is set
// - `PINNED`, `RENEW`, `WILD` and `REPAINTED`
// - 8 to 15: 1 more than the variant you chose there, or 0
//
// In a plan's frame order: the survey marks what the paint changed, and a heap that comes down hands
// over what you did there, held until then in `Shown.asks`. The solver renews what is marked and
// keeps to pins and choices, dropping a choice it can't keep. The links read the towns just painted
// and your choices, and pin the roads they add. The replay and the next heap read your choices

import { d, type TgpuRoot } from 'typegpu';
import { CELLS } from './grid.ts';

export const ROADS = 15;
export const PINNED = 1 << 4;
/** Solve the cell again. */
export const RENEW = 1 << 5;
/** A heap came down by chance there: anything goes, and roads may end. */
export const WILD = 1 << 6;
/** The land has just changed there, and a town on it fills up with streets. */
export const REPAINTED = 1 << 7;
export const CHOSEN = 0xff00;
export const CHOICE = 8;

export const createPlan = (root: TgpuRoot) =>
  root.createBuffer(d.arrayOf(d.u32, CELLS)).$usage('storage').$name('plan');

export type Plan = ReturnType<typeof createPlan>;
