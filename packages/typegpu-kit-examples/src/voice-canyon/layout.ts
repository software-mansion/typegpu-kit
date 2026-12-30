// Where things stand, in world units: x along the message, y up from the chat, z towards the reader.

import { d, std } from 'typegpu';
import { BARS, waveform } from './voice.ts';

/** The grid under the voice bubble, and the bubble's size. */
export const CELLS = { x: 960, z: 336 } as const;
export const SIZE = { x: 10, z: 3.5 } as const;
export const CELL = SIZE.x / CELLS.x;
export const HALF = d.vec2f(SIZE.x / 2, SIZE.z / 2);

/** How thick a flat bubble is, and how high the plateau of the open one lies. */
export const FLAT = 0.07;
export const PLATEAU = 2.05;

/** The waveform: from where to where it runs. */
export const WAVE = { from: -3.45, to: 3.85 } as const;
export const PITCH = (WAVE.to - WAVE.from) / BARS;
/** The play button and the speed chip, which lie on the plateau. */
export const PLAY = { x: -4.08, z: 0, radius: 0.4 } as const;
export const CHIP = { x: 4.42, z: -0.8, half: d.vec2f(0.33, 0.2) } as const;
/** Where the river springs, beside the play button. */
export const SPRING = { x: -3.24 } as const;

export const xAt = (s: number) => WAVE.from + s * (WAVE.to - WAVE.from);
export const shareAt = (x: number) =>
  Math.min(Math.max((x - WAVE.from) / (WAVE.to - WAVE.from), 0), 1);

const smooth = (from: number, to: number, x: number) => {
  const t = Math.min(Math.max((x - from) / (to - from), 0), 1);
  return t * t * (3 - 2 * t);
};
const bump = (at: number, wide: number, x: number) => Math.exp(-(((x - at) / wide) ** 2));

/** The falls: where the river drops, how far down, over what length. */
export const FALLS = [
  { s: 0.115, drop: 0.07, over: 0.012 },
  { s: 0.318, drop: 0.3, over: 0.011 },
  { s: 0.435, drop: 0.036, over: 0.006 },
  { s: 0.472, drop: 0.036, over: 0.006 },
  { s: 0.508, drop: 0.036, over: 0.006 },
  { s: 0.544, drop: 0.036, over: 0.006 },
  { s: 0.765, drop: 0.72, over: 0.011 },
] as const;

/** Hollows that stay full: how deep, where, how long. The last one is the answer. */
const POOLS = [
  { s: 0.34, deep: 0.1, long: 0.02 },
  { s: 0.632, deep: 0.11, long: 0.036 },
  { s: 0.808, deep: 0.13, long: 0.028 },
  { s: 0.95, deep: 0.13, long: 0.04 },
] as const;

/** The last pool, over the one word that was asked for. */
export const ANSWER = { x: xAt(0.95), z: 0 };

/** One column of the relief: the river's bed, the bed without its pools, its middle, and half its width. */
export const Column = d.struct({ bed: d.f32, lip: d.f32, middle: d.f32, half: d.f32 });

/** The river along the message. Loud words cut gorges, pauses widen into pools. */
export function riverAt(x: number) {
  const s = (x - WAVE.from) / (WAVE.to - WAVE.from);
  let bed = 1.8 - 0.1 * smooth(0, 0.09, s) - 0.24 * Math.min(Math.max(s, 0), 1);
  for (const { s: at, drop, over } of FALLS) bed -= drop * smooth(at - over, at + over, s);
  const lip = bed;
  for (const { s: at, deep, long } of POOLS) bed -= deep * bump(at, long, s);
  const middle =
    0.42 + 0.24 * Math.sin(s * 17 + 0.4) * smooth(0, 0.12, s) + 0.08 * Math.sin(s * 41 + 1);
  let half = 0.25 + 0.04 * Math.sin(s * 29);
  half += 0.13 * bump(0.632, 0.045, s) + 0.14 * bump(0.95, 0.045, s) + 0.08 * bump(0.35, 0.03, s);
  half += 0.05 * bump(0.77, 0.04, s) - 0.05 * bump(0.3, 0.03, s);
  return { bed, lip, middle, half };
}

ANSWER.z = riverAt(ANSWER.x).middle;

export const columns = () =>
  Array.from({ length: CELLS.x }, (_, i) => riverAt((i + 0.5) * CELL - SIZE.x / 2));

export const bars = waveform();

/** Texture coordinates over the bubble. */
export const uvOf = (p: d.v2f) => {
  'use gpu';
  return p / d.vec2f(SIZE.x, SIZE.z) + 0.5;
};

const ROUND = 0.5;
/** Where the bubble's left side runs, flaring into its tail at the front. */
const leftAt = (z: number) => {
  'use gpu';
  const t = std.saturate((z - 0.85) / 0.88);
  return -4.72 - 0.28 * t * t * t;
};

/** How far `p` lies outside the bubble, negative inside. */
export const bubble = (p: d.v2f) => {
  'use gpu';
  const left = leftAt(p.y);
  const q = d.vec2f(p.x - (5 + left) / 2, p.y);
  const half = d.vec2f((5 - left) / 2, SIZE.z / 2);
  const round = std.select(d.f32(ROUND), d.f32(0.03), q.x < 0 && q.y > 0);
  const e = std.abs(q) - half + round;
  return std.length(std.max(e, d.vec2f())) + std.min(std.max(e.x, e.y), 0) - round;
};

/** Points round the bubble's outline, clockwise from above, for the cut through the rock. */
export function outline(points: number): d.v2f[] {
  const found: d.v2f[] = [];
  const middle = { x: 0, z: 0 };
  // Even steps along a rectangle of the bubble's size, each pulled in to the outline
  const long = 2 * (SIZE.x + SIZE.z);
  for (let i = 0; i < points; i++) {
    let at = (i / points) * long;
    let x = -SIZE.x / 2;
    let z = -SIZE.z / 2;
    if (at < SIZE.x) x += at;
    else if ((at -= SIZE.x) < SIZE.z) [x, z] = [SIZE.x / 2, z + at];
    else if ((at -= SIZE.z) < SIZE.x) [x, z] = [SIZE.x / 2 - at, SIZE.z / 2];
    else z = SIZE.z / 2 - (at - SIZE.x);
    // Bisect from a point inside, straight across, so the sides stay straight
    middle.x = Math.min(Math.max(x, -4.1), 4.4);
    middle.z = Math.min(Math.max(z, -1.1), z > 0 && x < -4 ? 1.7 : 1.1);
    let inside = 0;
    let outside = 1.2;
    for (let step = 0; step < 24; step++) {
      const t = (inside + outside) / 2;
      const p = d.vec2f(middle.x + (x - middle.x) * t, middle.z + (z - middle.z) * t);
      if (bubble(p) < 0) inside = t;
      else outside = t;
    }
    found.push(
      d.vec2f(middle.x + (x - middle.x) * inside, middle.z + (z - middle.z) * inside),
    );
  }
  return found;
}
