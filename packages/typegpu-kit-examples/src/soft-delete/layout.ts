import { CELLS, COWARD } from './files.ts';

/** The window: its middle, its size and the plane its face stands in. */
export const WINDOW = { x: -8.9, y: 19.35, width: 19.2, height: 12, z: 9, radius: 0.55 } as const;
/** Heights of its title bar and its footer. */
export const HEAD = 1.75;
export const FOOT = 0.85;
export const COLUMNS = 6;
export const ROWS = 4;
/** Size a file is drawn at in its cell, and how far it stands off the window's face. */
export const ICON = 0.8;
const OFF = 0.35;

export const LEFT = WINDOW.x - WINDOW.width / 2;
export const RIGHT = WINDOW.x + WINDOW.width / 2;
export const TOP = WINDOW.y + WINDOW.height / 2;
export const BOTTOM = WINDOW.y - WINDOW.height / 2;
export const PITCH = {
  x: (WINDOW.width - 0.7) / COLUMNS,
  y: (WINDOW.height - HEAD - FOOT - 0.1) / ROWS,
} as const;

/** Buttons at the right of the title bar: the left and right of each, from the window's middle. */
export const BUTTONS = {
  all: [3.1, 5.95],
  bin: [6.2, 9.15],
} as const;
export type ButtonName = keyof typeof BUTTONS;
export const BUTTON_Y = WINDOW.height / 2 - HEAD / 2;
export const BUTTON_TALL = 0.98;

/** The middle of a cell of the window, counted along its rows. */
export function cellAt(index: number): [number, number, number] {
  const cell = index % CELLS;
  const column = cell % COLUMNS;
  const row = Math.floor(cell / COLUMNS);
  return [
    LEFT + 0.35 + PITCH.x * (column + 0.5),
    TOP - HEAD - PITCH.y * (row + 0.5) + 0.22,
    WINDOW.z + OFF + (index === COWARD ? 0.1 : 0),
  ];
}

/** The cell at a point of the window's face, or -1. */
export function cellUnder(x: number, y: number) {
  const column = Math.floor((x - LEFT - 0.35) / PITCH.x);
  const row = Math.floor((TOP - HEAD - y) / PITCH.y);
  if (column < 0 || column >= COLUMNS || row < 0 || row >= ROWS) return -1;
  return row * COLUMNS + column;
}

/** The button at a point of the window's face. */
export function buttonUnder(x: number, y: number): ButtonName | undefined {
  if (Math.abs(y - WINDOW.y - BUTTON_Y) > BUTTON_TALL * 0.65) return undefined;
  const at = x - WINDOW.x;
  if (at > BUTTONS.all[0] && at < BUTTONS.all[1]) return 'all';
  if (at > BUTTONS.bin[0] && at < BUTTONS.bin[1]) return 'bin';
  return undefined;
}

export const inWindow = (x: number, y: number, margin = 0) =>
  x > LEFT - margin && x < RIGHT + margin && y > BOTTOM - margin && y < TOP + margin;
