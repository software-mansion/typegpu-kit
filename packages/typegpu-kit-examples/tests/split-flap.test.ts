import { expect, it } from 'vitest';
import { gridFor } from '../src/split-flap/board.ts';
import {
  FACE,
  FIELD,
  FIELDS,
  FLIGHTS,
  PINNED,
  PLANE,
  typeset,
  WHALE,
  type Calls,
} from '../src/split-flap/flights.ts';
import { PRINTS } from '../src/split-flap/reel.ts';

const SIZES = [
  { width: 1280, height: 800 },
  { width: 2560, height: 1080 },
  { width: 800, height: 800 },
  { width: 390, height: 844 },
];
const quiet: Calls = { departed: new Set(), leaving: FLIGHTS, found: false };

/** Reads a row of the board back from its cells. */
function rowOf(cells: Uint32Array, columns: number, row: number) {
  return [...cells.subarray(row * columns, (row + 1) * columns)]
    .map((cell) => PRINTS[cell & 0xff]!.character)
    .join('');
}

it.each(SIZES)('sets $width by $height with whole flights and few enough fields', (size) => {
  const grid = gridFor(size, 3300);
  const { cells, places } = typeset(grid, { ...quiet, departed: new Set([WHALE]), found: true });
  expect(cells).toHaveLength(grid.columns * grid.rows);
  // One field more than a byte holds would write into the pin
  expect(new Set(cells.map((cell) => cell >>> FIELD)).size).toBeLessThan(FIELDS);
  expect(cells.some((cell) => cell >= PINNED)).toBe(false);

  for (const show of [PLANE, WHALE, FACE]) {
    expect(places.some(({ flight }) => flight.show === show)).toBe(true);
  }
  for (const { row, column, lines, flight } of places) {
    expect(row + lines).toBeLessThanOrEqual(grid.rows);
    expect(rowOf(cells, grid.columns, row).slice(column)).toContain(flight.to);
  }
});

it('pins the flight that leaves, and prints what the face found', () => {
  const grid = gridFor(SIZES[0]!, 3300);
  const { cells, places } = typeset(grid, { ...quiet, leaving: WHALE });
  const { row } = places.find(({ flight }) => flight.show === WHALE)!;
  const pinned = [...cells.keys()].filter((i) => cells[i]! >= PINNED);
  expect(pinned.length).toBeGreaterThan(0);
  expect(new Set(pinned.map((i) => Math.floor(i / grid.columns)))).toEqual(new Set([row]));

  const board = (calls: Calls) => {
    const set = typeset(grid, calls);
    return set.places.map((place) => rowOf(set.cells, grid.columns, place.row)).join('\n');
  };
  expect(board(quiet)).not.toContain('YOUR EX, DO NOT BOARD');
  expect(board({ ...quiet, found: true })).toContain('YOUR EX, DO NOT BOARD');
});
