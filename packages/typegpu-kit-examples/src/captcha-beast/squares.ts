// The nine squares and the button beside them, and the ways between them. Squares count from the
// bottom left, row by row upwards

import type { Layout } from './layout.ts';

export const SQUARES = 9;
/** The button, as a place beside the squares. */
export const BUTTON = 9;
export const CENTRE = 4;

export const columnOf = (square: number) => square % 3;
export const rowOf = (square: number) => Math.floor(square / 3);

/** The squares that share a gutter with one. */
export const beside = (square: number) =>
  [
    columnOf(square) > 0 ? square - 1 : -1,
    columnOf(square) < 2 ? square + 1 : -1,
    rowOf(square) > 0 ? square - 3 : -1,
    rowOf(square) < 2 ? square + 3 : -1,
  ].filter((next) => next >= 0);

/** The squares from which the cat leaps to the button, the nearest first. */
const doors = ({ wide }: Layout) => (wide ? [0, 3, 6] : [2, 1, 0]);

/** The square at a point of the board, the button, or none. */
export function placeAt({ board }: Layout, x: number, y: number): number | undefined {
  const { button } = board;
  if (Math.abs(x - button.x) < button.z && Math.abs(y - button.y) < button.w) return BUTTON;
  if (Math.abs(x) >= 1.5 || Math.abs(y) >= 1.5) return undefined;
  return Math.floor(y + 1.5) * 3 + Math.floor(x + 1.5);
}

/** The shortest way through open squares, without the first one, if there is one. */
export function wayBetween(
  layout: Layout,
  from: number,
  to: number,
  open: (square: number) => boolean,
): number[] | undefined {
  // A cat that stands at the grid's edge leaps past its shutters
  const edge = layout.wide ? columnOf(from) === 0 : columnOf(from) === 2;
  if (to === BUTTON && edge) return [BUTTON];
  const next = (place: number) => {
    const ways = place === BUTTON ? doors(layout) : beside(place);
    return to === BUTTON && doors(layout).includes(place) ? [BUTTON] : ways.filter(open);
  };
  const before = new Map([[from, from]]);
  const queue = [from];
  for (const place of queue) {
    if (place === to) break;
    for (const ahead of next(place)) {
      if (before.has(ahead)) continue;
      before.set(ahead, place);
      queue.push(ahead);
    }
  }
  if (!before.has(to)) return undefined;
  const way: number[] = [];
  for (let at = to; at !== from; at = before.get(at)!) way.unshift(at);
  return way;
}
