// What hangs in the air of a tile: snow, bubbles or nothing

import { randf } from '@typegpu/noise';
import { d, std } from 'typegpu';

export type Air = (at: d.v2f, time: number) => number;

/** Still air. */
export const still: Air = () => {
  'use gpu';
  return d.f32(0);
};

/** Flakes that fall and sway, `at` from -1 to 1 up and down the tile. */
export const snow: Air = (at, time) => {
  'use gpu';
  let most = d.f32(0);
  for (let i = d.u32(0); i < 2; i++) {
    const layer = d.f32(i);
    const p = at * (3.2 + layer * 1.6) + d.vec2f(layer * 7, time * (0.55 + layer * 0.3));
    const cell = std.floor(p);
    randf.seed3(d.vec3f(cell, layer));
    const spot = d.vec2f(randf.sample(), randf.sample()) * 0.5 + 0.25;
    const sway = std.sin(time * 1.3 + randf.sample() * 6) * 0.14;
    const size = 0.05 + 0.05 * randf.sample();
    const off = std.length(std.fract(p) - spot - d.vec2f(sway, 0));
    most = std.max(most, std.smoothstep(size * 1.5, size * 0.7, off));
  }
  return most * 0.55;
};

/** Rings that rise. */
export const bubbles: Air = (at, time) => {
  'use gpu';
  const p = at * d.vec2f(2.4, 1.7) - d.vec2f(0, time * 0.32);
  randf.seed2(std.floor(p));
  const spot = d.vec2f(randf.sample(), randf.sample()) * 0.4 + 0.3;
  const radius = 0.07 + 0.09 * randf.sample();
  const there = std.step(0.45, randf.sample());
  const off = std.abs(std.length(std.fract(p) - spot) - radius);
  return std.smoothstep(0.045, 0.02, off) * 0.5 * there;
};
