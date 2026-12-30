// Where the window's parts lie on the page, in pixels, for any size and shape of screen

/** Sizes in units that make a 1280 by 800 screen 1 a pixel. */
const MARGIN = 16;
const BAR = 40;
const FOOT = 26;
/** Code: a character's width and a line's height, and columns of line numbers. */
const CODE = { advance: 9.4, line: 21.5 };
export const GUTTER = 5;
/** Columns of code that show on any screen: as many as reach the end of every slip. */
const COLUMNS = 40;
const SIDEBAR = 176;
/** Columns of the map, its margins, and the width of one. */
const MAP = { columns: 64, before: 12, after: 14, column: 4.4 };
/** A character's width in the map as a share of its height. */
const SLIM = 1 / 1.8;

export type Point = readonly [number, number];
/** Left, top, right and bottom. */
export type Rect = readonly [number, number, number, number];

export interface Layout {
  /** Pixels to a unit of the design. */
  readonly unit: number;
  readonly window: Rect;
  /** Below the bar, above the foot: the files, the code with its numbers, and the map. */
  readonly side: Rect;
  readonly code: Rect;
  readonly map: Rect;
  readonly bar: Rect;
  readonly foot: Rect;
  readonly advance: number;
  readonly line: number;
  /** Top left of the code's first character, unscrolled. */
  readonly text: Point;
  /** Pixels to a column of the map, and its first character's top left. */
  readonly scale: number;
  readonly origin: Point;
  /** The tab's dot for unsaved changes. */
  readonly dot: Point;
}

/** Lays the window out for a screen and a map of so many lines. */
export function layOut(width: number, height: number, lines: number): Layout {
  const unit = Math.sqrt(width * height) / Math.sqrt(1280 * 800);
  const narrow = width / unit < 900;
  const margin = MARGIN * unit * (narrow ? 0.7 : 1);
  const [left, top, right, bottom] = [margin, margin, width - margin, height - margin];
  const under = top + BAR * unit;
  const above = bottom - FOOT * unit;
  const across = MAP.columns + (MAP.before + MAP.after) / MAP.column;
  const fits = Math.min(
    MAP.column * unit,
    ((right - left) * 0.42) / across,
    ((above - under - 18 * unit) * SLIM) / lines,
  );
  // A sliver of a window has no room for a map, but the camera is measured by it
  const scale = Math.max(fits, 0.1 * unit);
  const mapLeft = right - scale * across;
  const codeLeft = left + (narrow ? 0 : SIDEBAR * unit);
  const inset = 4 * unit;
  const room = Math.max(1, mapLeft - codeLeft - inset);
  const advance = Math.min(CODE.advance * unit, room / (GUTTER + COLUMNS));
  return {
    unit,
    window: [left, top, right, bottom],
    side: [left, under, codeLeft, above],
    code: [codeLeft, under, mapLeft, above],
    map: [mapLeft, under, right, above],
    bar: [left, top, right, under],
    foot: [left, above, right, bottom],
    advance,
    line: CODE.line * unit,
    text: [codeLeft + inset + GUTTER * advance, under + 10 * unit],
    scale,
    origin: [mapLeft + (MAP.before / MAP.column) * scale, under + 10 * unit],
    dot: [codeLeft + (12 + 9.7 * 8.2) * unit, (top + under) / 2],
  };
}

/** A map character's size in pixels. */
export const mapCell = (layout: Layout): Point => [layout.scale, layout.scale / SLIM];
