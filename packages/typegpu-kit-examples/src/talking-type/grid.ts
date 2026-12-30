import { d } from 'typegpu';

// The cells a creature is set in. They move, turn and are drawn with it, so a letter that stays in
// its cell rides along

export const COLUMNS = 88;
export const ROWS = 40;
export const CELLS = COLUMNS * ROWS;
/** A cell's width and height, in em of the letter it holds. */
export const CELL = d.vec2f(0.54, 0.78);
/** How far above the baseline a letter is held, in em, in its cell and everywhere else. */
export const HELD = 0.3;
/** What a cell without a letter holds. */
export const BLANK = 0xffff;
/** The bits of a cell that say which letter it holds, and the one that says it keeps it. */
export const LETTER = 0xffff;
export const KEPT = 0x10000;

/** The regions a cell is compared with a letter in, from its middle in em with y up. */
const across = 0.15;
export const REGIONS = [
  d.vec2f(-across, 0.26),
  d.vec2f(across, 0.28),
  d.vec2f(-across, -0.01),
  d.vec2f(across, 0.01),
  d.vec2f(-across, -0.28),
  d.vec2f(across, -0.26),
] as const;
/** The radius of a region, in em. */
export const REACH = 0.17;
