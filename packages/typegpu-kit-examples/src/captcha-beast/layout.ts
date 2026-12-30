// Where everything lies on the picture, without a GPU: the grid, its character cells, the headline
// and the button. Board units measure one square and its gutter as 1, from the grid's centre, y up

import type { SizeSource } from '@typegpu/kit';
import { d } from 'typegpu';

/** Most character cells a picture holds. */
export const MOST_CELLS = 32_768;
/** Texels of the source picture across and down a cell. */
export const TEXELS = { across: 4, down: 7 };
/** A cell's height over its width. */
const TALL = TEXELS.down / TEXELS.across;
/** A gutter's width in board units, before it is rounded to whole cells. */
const GUTTER = 0.075;
/** A tall picture's height over its grid's: the headline, the grid and the button. */
const TALLEST = 2.14;

export const Board = d.struct({
  /** The picture in pixels. */
  size: d.vec2f,
  /** The grid's centre in pixels. */
  centre: d.vec2f,
  /** Pixels of a board unit. */
  pitch: d.f32,
  /** Pixels per point. */
  ratio: d.f32,
  /** A cell in pixels, and the corner of the first one. */
  cell: d.vec2f,
  origin: d.vec2f,
  cells: d.vec2u,
  /** A gutter's width and height in board units. */
  gutter: d.vec2f,
  /** The button's centre and half size in board units. */
  button: d.vec4f,
  /** The size of the button's word in board units. */
  label: d.f32,
});

export interface Layout {
  readonly board: d.InferInput<typeof Board> & {
    readonly centre: d.v2f;
    readonly gutter: d.v2f;
    readonly button: d.v4f;
    readonly pitch: number;
    readonly label: number;
  };
  /** Whether the button stands beside the grid, not under it. */
  readonly wide: boolean;
  /** The headline's top left corner in pixels, and its size in points. */
  readonly headline: { readonly x: number; readonly y: number; readonly em: number };
  /** The size of the source picture. */
  readonly source: { readonly width: number; readonly height: number };
}

/** Lays the picture out with `detail` cells across a square. */
export function layOut({ width, height, pixelRatio = 1 }: SizeSource, detail: number): Layout {
  const wide = width / height > 0.9;
  const short = Math.min(width, height);
  const margin = short * (wide ? 0.055 : 0.045);

  const side = wide
    ? Math.min(height - margin * 2, (width - margin * 3) * 0.66)
    : Math.min(width - margin * 2, (height - margin * 2) / TALLEST);
  const pitch = side / (3 + GUTTER * 1.4);
  // As many cells as asked for, if the whole picture may hold them
  const most = pitch * Math.sqrt((MOST_CELLS * 0.94 * TALL) / (width * height));
  const across = Math.max(6, Math.min(Math.round(detail), Math.floor(most)));
  const down = Math.round(across / TALL);
  const gutter = d.vec2f(
    Math.max(1, Math.round(GUTTER * across)) / across,
    Math.max(1, Math.round(GUTTER * down)) / down,
  );
  // The words and the grid sit together in the middle of a wide picture
  const words = wide ? Math.min(side * 0.72, width - side - margin * 3) : side;
  const left = (width - (wide ? words + margin + side : side)) / 2;
  const em = wide ? words / 4.72 : side / 5.6;
  /** Room under a tall picture's grid, for the button with a cat on it. */
  const room = pitch * 1.3;
  const spare = height - side - em * 4 - room;
  const centre = wide
    ? d.vec2f(left + words + margin + side / 2, height / 2)
    : d.vec2f(width / 2, spare * 0.45 + em * 4 + side / 2);
  const top = wide ? centre.y - side / 2 + em * 0.02 : centre.y - side / 2 - em * 3.85;

  const half = d.vec2f((wide ? words : side) / 2 / pitch, wide ? 0.2 : 0.22);
  const middle = wide
    ? d.vec2f((left + words / 2 - centre.x) / pitch, -side / 2 / pitch + half.y + 0.07)
    : d.vec2f(0, -side / 2 / pitch - 1.02);

  const cell = d.vec2f(pitch / across, pitch / down);
  // Whole cells from the grid's corner, so that a gutter never cuts one
  const corner = [centre.x - (1.5 + gutter.x / 2) * pitch, centre.y - (1.5 + gutter.y / 2) * pitch];
  const before = [Math.ceil(corner[0]! / cell.x), Math.ceil(corner[1]! / cell.y)];
  const origin = d.vec2f(corner[0]! - before[0]! * cell.x, corner[1]! - before[1]! * cell.y);
  const cols = Math.ceil((width - origin.x) / cell.x);
  const rows = Math.min(Math.floor(MOST_CELLS / cols), Math.ceil((height - origin.y) / cell.y));

  return {
    wide,
    board: {
      size: d.vec2f(width, height),
      centre,
      pitch,
      ratio: pixelRatio,
      cell,
      origin,
      cells: d.vec2u(cols, rows),
      gutter,
      button: d.vec4f(middle.x, middle.y, half.x, half.y),
      label: (em * 0.56) / pitch,
    },
    headline: { x: left, y: top, em: em / pixelRatio },
    source: { width: cols * TEXELS.across, height: rows * TEXELS.down },
  };
}
