// The page as it is laid out: which cells are where, and which are selected

import { d } from 'typegpu';
import { createBudget, type Place } from './budget.ts';
import type { Point } from './cat.ts';
import { LEFT, type PageSize, PITCH, ROW, TABS, TOP } from './layout.ts';
import { columnsOf, linesFor, monthsFor } from './writing.ts';

/** The cell that is selected as the file opens. */
export const HOME_CELL: Place = { column: 2, row: 9 };

export interface Range {
  readonly from: Place;
  readonly to: Place;
}

/** A budget laid out on a page of any size, a new one whenever that changes. */
export function createSheet(first: PageSize) {
  let size = first;
  let budget = createBudget(monthsFor(size), linesFor(size));
  let columns: readonly number[] = columnsOf(size, budget.months);
  let selected: Range = { from: HOME_CELL, to: HOME_CELL };
  /** The page no longer says what the budget does. */
  let dirty = true;

  /** The box of a range of cells: left, top, right and bottom. */
  const boxOf = ({ from, to }: Range) =>
    d.vec4f(
      LEFT + columns[from.column]! * PITCH,
      TOP + from.row * ROW,
      LEFT + columns[to.column + 1]! * PITCH,
      TOP + (to.row + 1) * ROW,
    );

  return {
    get size() {
      return size;
    },
    get budget() {
      return budget;
    },
    /** The slot that each column begins at. */
    get columns() {
      return columns;
    },
    get selected() {
      return selected;
    },
    boxOf,
    /** Where a cell's figure is. */
    figureAt(place: Place): Point {
      const box = boxOf({ from: place, to: place });
      return { x: box.z - 26, y: (box.y + box.w) / 2 };
    },
    /** The cell at a point of the page, if there is one. */
    cellAt({ x, y }: Point): Place | undefined {
      if (x < LEFT || y < TOP || y > size.height - TABS) return undefined;
      const slot = (x - LEFT) / PITCH;
      const column = columns.findIndex((start, k) => slot >= start && slot < (columns[k + 1] ?? 0));
      return column < 0 ? undefined : { column, row: Math.floor((y - TOP) / ROW) };
    },
    select(from: Place, to = from) {
      selected = { from, to };
      dirty = true;
    },
    /** Has the page written again. */
    touch() {
      dirty = true;
    },
    /** Whether the page has changed since this was last asked. */
    changed() {
      const was = dirty;
      dirty = false;
      return was;
    },
    fit(next: PageSize) {
      size = next;
      budget = createBudget(monthsFor(size), linesFor(size));
      columns = columnsOf(size, budget.months);
      selected = { from: HOME_CELL, to: HOME_CELL };
      dirty = true;
    },
  };
}

export type Sheet = ReturnType<typeof createSheet>;
