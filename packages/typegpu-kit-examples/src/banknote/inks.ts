// The two inks, the paper and the desk, as the display shows them

import { d } from 'typegpu';

const hex = (code: string) =>
  d.vec3f(
    ...([1, 3, 5].map((at) => parseInt(code.slice(at, at + 2), 16) / 255) as [
      number,
      number,
      number,
    ]),
  );

export const Inks = d.struct({
  /** The engraver's ink: portrait, numerals and frame. */
  first: d.vec3f,
  /** The lacework's ink. */
  second: d.vec3f,
  paper: d.vec3f,
  desk: d.vec3f,
});

const set = (first: string, second: string, paper: string, desk: string) => ({
  first: hex(first),
  second: hex(second),
  paper: hex(paper),
  desk: hex(desk),
});

/** Printings of the note, by name. */
export const PRINTINGS = {
  'plum and vermilion': set('#24123f', '#ef3d23', '#e3ecd9', '#0f4a43'),
  'bottle and rose': set('#06352f', '#e0357c', '#f3e9dc', '#f2a516'),
  'cobalt and tangerine': set('#10207a', '#f26a00', '#ece9f3', '#d9455f'),
} as const;

export type Printing = keyof typeof PRINTINGS;
