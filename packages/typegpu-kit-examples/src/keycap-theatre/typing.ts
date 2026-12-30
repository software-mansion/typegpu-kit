// What a finger types: the name of what lies under it, in whole words that stand in fixed places on
// every other row, so that strokes in any direction leave text to read from the left

import { d, std, tgpu } from 'typegpu';
import { Matter } from './palette.ts';
import { legendOf, type Legend } from './strokes.ts';
import type { Stroke } from './touch.ts';

const NAMES: Record<keyof typeof Matter, string> = {
  field: 'WIND',
  body: 'HORSE',
  hair: 'MANE',
  dark: 'HOOF',
  ground: 'GRASS',
  water: 'SEA',
  foam: 'FOAM',
  skin: 'HAND',
  nail: 'NAIL',
  sun: 'SUN',
};
const WORDS = (Object.keys(Matter) as (keyof typeof Matter)[]).map((matter) => NAMES[matter]);
/** Keys from the start of a word to the start of the next, with a gap after the longest. */
const PLACES = 6;
/** Keys that each row's words stand further left than the row before, for a brickwork of words. */
const STAGGER = 2;
/** What `glyphAt` gives for the gap after a word. */
export const GAP = 1000;

const letters = tgpu.const(
  d.arrayOf(d.u32, WORDS.length * PLACES),
  WORDS.flatMap((word) =>
    Array.from({ length: PLACES }, (_, i) => (i < word.length ? legendOf(word[i] as Legend) : GAP)),
  ),
);

/** The place of a whole number, of either sign, in a row that repeats after `length`. */
export const placeOf = (at: number, length: number) => {
  'use gpu';
  const over = at % d.i32(length);
  return d.u32((over + d.i32(length)) % d.i32(length));
};

/** The place of a cell in its word. */
export const letterOf = (cell: d.v2i) => {
  'use gpu';
  return placeOf(cell.x + cell.y * STAGGER, PLACES);
};

/** The legend of a word's place, or `GAP`. */
export const glyphAt = (matter: number, place: number) => {
  'use gpu';
  return letters.$[matter * PLACES + place];
};

/** Whether a stroke passes the word that a cell belongs to, in the last frame. */
export const isTyped = (cell: d.v2i, middle: d.v2f, stroke: d.Infer<typeof Stroke>) => {
  'use gpu';
  if ((cell.y & 1) !== 0) return false;
  const way = stroke.here - stroke.last;
  const above = middle.y - 1;
  const below = middle.y + 1;
  if (std.max(stroke.here.y, stroke.last.y) < above) return false;
  if (std.min(stroke.here.y, stroke.last.y) > below) return false;
  // The part of the stroke that lies beside this row
  let first = d.f32(0);
  let final = d.f32(1);
  if (std.abs(way.y) > 1e-3) {
    first = std.saturate((above - stroke.last.y) / way.y);
    final = std.saturate((below - stroke.last.y) / way.y);
  }
  const a = stroke.last.x + way.x * first;
  const b = stroke.last.x + way.x * final;
  const start = middle.x - 0.5 - d.f32(letterOf(cell));
  return std.max(a, b) >= start && std.min(a, b) < start + PLACES;
};
