// The page's few colours, as shown on screen, and helpers both sides of the scene share

import { d, std, tgpu } from 'typegpu';

export const DEGREE = Math.PI / 180;

export type Tint = readonly [red: number, green: number, blue: number];

export const INK: Tint = [0.114, 0.106, 0.137];
export const PAPER: Tint = [0.957, 0.937, 0.894];
/** A colleague who can join, one who can't, and everyone at once. */
export const YES: Tint = [1, 0.77, 0.19];
export const NO: Tint = [0.155, 0.14, 0.185];
export const DONE: Tint = [0.07, 0.6, 0.42];

/** 1 up to `from`, falling smoothly to 0 at `to`. */
export const falling = tgpu.fn(
  [d.f32, d.f32, d.f32],
  d.f32,
)((from, to, x) => {
  'use gpu';
  return 1 - std.smoothstep(from, to, x);
});
