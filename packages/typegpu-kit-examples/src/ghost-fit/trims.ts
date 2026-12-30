// What is sewn on to the cloth, drawn from where a pixel lies on it: ribs, stitches, the maker's label,
// buttons and a pocket

import { d, std } from 'typegpu';

/** A line across `x` every `every`, `wide` of it raised, faded out where it is finer than a pixel. */
export const ribs = (x: number, every: number) => {
  'use gpu';
  const wide = std.fwidth(x) / every;
  return std.cos((x / every) * Math.PI * 2) * (1 - std.smoothstep(0.25, 0.5, wide));
};

/** How much of a stitched line, a thread wide, lies `off` metres away in a pixel `wide` across. */
export const thin = (off: number, wide: number) => {
  'use gpu';
  return 1 - std.smoothstep(0.0011, 0.0012 + wide, off);
};

/** The maker's label: white satin, eight columns of the yoke wide, with a woven name across it. */
export const label = (uv: d.v2f) => {
  'use gpu';
  const u = std.fract((uv.x - 0.04) / 0.1);
  const v = (uv.y - 0.02) / 0.03;
  // Signed by hand: loops along a line, taller where a capital or an ascender stands
  const capital = (u - 0.17) / 0.03;
  const tall = 0.1 + 0.13 * std.exp(-capital * capital) + 0.07 * std.saturate(std.sin(u * 23));
  const pen = 0.52 + std.sin(u * 78) * tall + std.sin(u * 31) * 0.03;
  const slope = std.cos(u * 78) * tall * 23;
  const off = std.abs(v - pen) / std.sqrt(1 + slope * slope);
  const soft = std.fwidth(uv.y) / 0.03;
  const ink = 1 - std.smoothstep(0.05, 0.07 + soft, off);
  const across = std.step(0.1, u) * std.step(u, 0.7);
  return std.mix(d.vec3f(0.86, 0.84, 0.8), d.vec3f(0.05), ink * across);
};

/** How much of a point down a buttoned edge is button, four of them 13 cm apart. */
export const horn = (uv: d.v2f) => {
  'use gpu';
  const at = d.vec2f(uv.x - 0.021, (std.fract(uv.y / 0.13) - 0.4) * 0.13);
  const soft = std.fwidth(uv.x) + 0.0002;
  const round = 1 - std.smoothstep(0.012 - soft, 0.012 + soft, std.length(at));
  const holes = std.smoothstep(0.0016, 0.0028, std.length(d.vec2f(std.abs(at.x) - 0.0036, at.y)));
  return round * holes * std.step(uv.y, 0.55);
};

/** Metres into the pocket on a hoodie's front, whose sides slant open for the hands. */
export const pouch = (uv: d.v2f) => {
  'use gpu';
  const wide = std.mix(d.f32(0.075), d.f32(0.13), std.saturate((uv.y - 0.2) / 0.09));
  return std.min(wide - std.abs(uv.x - 0.188), uv.y - 0.19);
};
