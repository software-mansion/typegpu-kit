// The glyphs people are made of: how each sits in a cell, and which parts of the cell it inks

import type { Baked } from '@typegpu/kit';
import { d } from 'typegpu';

/** Regions a cell is compared in, across and down. */
export const ACROSS = 3;
export const DOWN = 4;
const REGIONS = ACROSS * DOWN;

/** A cell's width against its height. */
export const ASPECT = 0.64;
/** The size of type against a cell's height, and where in the cell its baseline is. */
const EM = 1.16;
const BASELINE = 0.925;
/** The widest a glyph gets, against the cell. Wider ones are condensed. */
const WIDEST = 0.97;
/** Samples per region, each way. */
const SAMPLES = 6;

const LETTERS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ';
const MARKS = '.,:;\'"`~-_=+*^!|/\\()<>[]{}?';
/** Marks too dense for a contour, which a muted temper needs all the same. */
const CURSES = '#%&@$';

/** The candidates in the order the matcher tries them: letters, marks, then curses. */
export const CANDIDATES = LETTERS + MARKS + CURSES;
export const FIRST_MARK = LETTERS.length;
export const FIRST_CURSE = LETTERS.length + MARKS.length;

/** The most characters a glyph index can name: printable ASCII from the space. */
const COUNT = 95;
/** The index of a character, 0 for a space and for one the font lacks. */
export const indexOf = (character: string) => {
  const index = character.charCodeAt(0) - 32;
  return index > 0 && index < COUNT ? index : 0;
};

/** A glyph in units of the cell's height, y down from the cell's top left, and in the atlas. */
export const Glyph = d.struct({
  /** Left, top, right and bottom. */
  box: d.vec4f,
  uv: d.vec4f,
});

/** What the matcher knows of a candidate: the ink in each of the regions, in reading order. */
export const Shape = d.struct({ first: d.vec4f, second: d.vec4f, third: d.vec4f, glyph: d.u32 });

const median = (a: number, b: number, c: number) =>
  Math.max(Math.min(a, b), Math.min(Math.max(a, b), c));

/** Lays every glyph into a cell and measures the ink it leaves in each region of it. */
export function measure({ data, atlas }: Baked) {
  const { width, height } = data.atlas;

  const placed = Array.from({ length: COUNT }, (_, index) => {
    const glyph = data.glyphs[String.fromCharCode(index + 32)];
    if (!glyph?.plane || !glyph.atlas) return undefined;
    const [left, bottom, right, top] = glyph.plane;
    const squash = Math.min(1, (WIDEST * ASPECT) / (glyph.advance * EM));
    const across = (x: number) => ASPECT / 2 + (x - glyph.advance / 2) * EM * squash;
    return {
      box: [across(left), BASELINE - top * EM, across(right), BASELINE - bottom * EM] as const,
      atlas: glyph.atlas,
      advance: glyph.advance * EM * squash,
    };
  });

  /** Whether glyph `index` inks the point `x`, `y` of the cell, both from 0 to 1. */
  const inked = (index: number, x: number, y: number) => {
    const glyph = placed[index];
    if (!glyph) return 0;
    const [left, top, right, bottom] = glyph.box;
    const u = (x * ASPECT - left) / (right - left);
    const v = (y - top) / (bottom - top);
    if (u < 0 || u > 1 || v < 0 || v > 1) return 0;
    const [a0, b0, a1, b1] = glyph.atlas;
    const at =
      (Math.floor(b0 + v * (b1 - b0 - 0.01)) * width + Math.floor(a0 + u * (a1 - a0 - 0.01))) * 4;
    return median(atlas[at]!, atlas[at + 1]!, atlas[at + 2]!) > 118 ? 1 : 0;
  };

  const inks = Array.from(CANDIDATES, (character) =>
    Array.from({ length: REGIONS }, (_, region) => {
      let ink = 0;
      for (let s = 0; s < SAMPLES * SAMPLES; s++) {
        const x = ((region % ACROSS) + ((s % SAMPLES) + 0.5) / SAMPLES) / ACROSS;
        const y = (Math.floor(region / ACROSS) + (Math.floor(s / SAMPLES) + 0.5) / SAMPLES) / DOWN;
        ink += inked(indexOf(character), x, y);
      }
      return ink / (SAMPLES * SAMPLES);
    }),
  );
  // Some regions no glyph fills, such as a cell's corners, so each counts against its fullest
  const fullest = Array.from({ length: REGIONS }, (_, region) =>
    Math.max(...inks.map((ink) => ink[region]!), 0.01),
  );

  return {
    /** The room each glyph takes in a line of type, in cell heights. */
    advances: placed.map((glyph) => glyph?.advance ?? ASPECT / 2),
    glyphs: placed.map((glyph) => ({
      box: d.vec4f(...(glyph?.box ?? ([0, 0, 0, 0] as const))),
      uv: glyph
        ? d.vec4f(
            glyph.atlas[0] / width,
            glyph.atlas[1] / height,
            glyph.atlas[2] / width,
            glyph.atlas[3] / height,
          )
        : d.vec4f(),
    })),
    shapes: inks.map((ink, i) => {
      const part = (from: number) =>
        d.vec4f(
          ink[from]! / fullest[from]!,
          ink[from + 1]! / fullest[from + 1]!,
          ink[from + 2]! / fullest[from + 2]!,
          ink[from + 3]! / fullest[from + 3]!,
        );
      return { first: part(0), second: part(4), third: part(8), glyph: indexOf(CANDIDATES[i]!) };
    }),
  };
}
