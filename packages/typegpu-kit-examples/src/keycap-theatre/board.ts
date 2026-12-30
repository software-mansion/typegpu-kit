// What the CPU says about the endless board each frame, and the grid of cells it has

import { d, std, tgpu } from 'typegpu';
import { SHIFTS } from './layout.ts';

/** Cells that exist at a time. The rest of the board is these again, as the window moves. */
export const CAPACITY = 16_384;
/** Columns and rows of the window, for a wide picture and for a tall one. */
export const WIDE = [160, 102] as const;
export const TALL = [100, 162] as const;
/** Texels of the picture along each side of a cell, two for each of its three regions. */
export const TEXELS = 6;

/** The height of a cap from its skirt to the rim of its top, in keys. */
export const CAP = 0.76;

/** Waves of travel that run out through the keys at a time. */
export const RIPPLES = 12;
export const Ripple = d.struct({
  /** Where it began, across the board and down it. */
  at: d.vec2f,
  /** Seconds since, or a negative number for none. */
  age: d.f32,
  strength: d.f32,
});

export const Board = d.struct({
  /** The first cell of the window, and how many it has. */
  origin: d.vec2i,
  size: d.vec2i,
  /** The left and far corner of the ordinary keyboard. */
  home: d.vec2f,
  /** Where the board opens from and closes to, and how far it is open, in keys. */
  source: d.vec2f,
  reach: d.f32,
  /** The middle of the picture. */
  stage: d.vec2f,
  time: d.f32,
  dt: d.f32,
  /** Where the sea begins, from the middle of the picture, and how high its breaker stands. */
  shore: d.f32,
  breaker: d.f32,
  /** The least and the greatest corner of what the figure may touch, from the picture's middle. */
  figure: d.vec4f,
  /** Whether the sea hides the figure, or the figure stands out of it. */
  drowns: d.f32,
  /** Keys that the ground under the horse has run past. */
  run: d.f32,
  /** How far Enter is down on its own. */
  pressing: d.f32,
  /** How far Enter shows in the open board too, from 0 to 1. */
  enter: d.f32,
  /** How far the case stands around the ordinary keyboard, from 0 to 1. */
  casing: d.f32,
  /** Whether the keys start where they belong, with nothing to move from. */
  fresh: d.f32,
  /** The settings. */
  relief: d.f32,
  byShape: d.f32,
  ripples: d.align(16, d.arrayOf(Ripple, RIPPLES)),
});

const SHIFT = tgpu.const(d.arrayOf(d.f32, 4), [...SHIFTS]);

/** How far a row is shifted right. */
export const shiftOf = (row: number) => {
  'use gpu';
  const k = d.u32(row) & 3;
  return SHIFT.$[k];
};

/** The cell that holds a point of the board, across and down. */
export const cellAt = (point: d.v2f) => {
  'use gpu';
  const row = std.floor(point.y);
  return d.vec2i(d.i32(std.floor(point.x - shiftOf(d.i32(row)))), d.i32(row));
};

/** The middle of a cell. */
export const middleOf = (cell: d.v2i) => {
  'use gpu';
  return d.vec2f(d.f32(cell.x) + 0.5 + shiftOf(cell.y), d.f32(cell.y) + 0.5);
};
