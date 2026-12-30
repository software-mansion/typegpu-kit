// The ordinary keyboard: five rows of wide and narrow keys that hold the cells of the endless one

import { legendOf, type Legend } from './strokes.ts';

/** How far each row of the endless board is shifted right, in keys, repeating every four rows. */
export const SHIFTS = [0, 0.5, 0.75, 0.25] as const;
export const ROWS = 5;
export const COLUMNS = 15;

/** What a key of the ordinary board is moulded in. */
export const Plastic = { letter: 0, modifier: 1, accent: 2 } as const;

/** Width in keys, legend and plastic; a word of letters is that many keys. */
type Entry = string | readonly [number, Legend | '', number?];
const M = Plastic.modifier;
const A = Plastic.accent;
const BOARD: readonly (readonly Entry[])[] = [
  [[1, '⎋', A], '1234567890-=', [2, '←', M]],
  [[1.5, '⇥', M], 'QWERTYUIOP[]', [1.5, '\\', M]],
  [[1.75, '⇪', M], "ASDFGHJKL;'", [2.25, '⏎', A]],
  [[2.25, '⇧', M], 'ZXCVBNM,./', [2.75, '⇧', M]],
  [
    [1.25, '^', M],
    [1.25, '≡', M],
    [1.25, '⌥', M],
    [6.25, ''],
    [1.25, '⌥', M],
    [1.25, '≡', M],
    [1.25, '←', M],
    [1.25, '→', M],
  ],
];

/** One key of the ordinary board: its edges from its board's left side, in keys. */
export interface HomeKey {
  readonly row: number;
  readonly from: number;
  readonly to: number;
  /** Legend index, or -1 for a blank cap. */
  readonly legend: number;
  readonly plastic: number;
}

/** Column of the cell in `row` that a cap from `from` to `to` becomes when the board breaks up. */
export const columnOf = (row: number, from: number, to: number) =>
  Math.round((from + to) / 2 - 0.5 - SHIFTS[row % SHIFTS.length]!);

export function homeKeys(): HomeKey[] {
  const keys: HomeKey[] = [];
  BOARD.forEach((entries, row) => {
    let at = 0;
    const put = (width: number, legend: Legend | '', plastic: number) => {
      keys.push({
        row,
        from: at,
        to: at + width,
        legend: legend ? legendOf(legend) : -1,
        plastic,
      });
      at += width;
    };
    for (const entry of entries) {
      if (typeof entry === 'string') {
        for (const letter of entry) put(1, letter as Legend, Plastic.letter);
      } else {
        put(entry[0], entry[1], entry[2] ?? Plastic.letter);
      }
    }
  });
  return keys;
}

/** The key that starts the show, and that the hand comes back to press: Enter. */
export const ENTER = { x: 13.875, row: 2 } as const;
