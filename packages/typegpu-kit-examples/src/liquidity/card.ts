import { d, std } from 'typegpu';

/** A flat picture on the screen or in the land, with its own coordinates. */
export const Card = d.struct({ position: d.vec4f, local: d.vec2f });

/** The corners of its two triangles, from -1 to 1. */
export const corner = (vertex: number) => {
  'use gpu';
  const right = vertex === 1 || vertex === 3 || vertex === 4;
  const high = vertex === 2 || vertex === 4 || vertex === 5;
  return d.vec2f(std.select(d.f32(-1), d.f32(1), right), std.select(d.f32(-1), d.f32(1), high));
};

/** Clip position of a point of the interface, on a surface of `size` points. */
export const toScreen = (size: d.v2f, points: d.v2f) => {
  'use gpu';
  const at = points / size;
  return d.vec4f(at.x * 2 - 1, 1 - at.y * 2, 0, 1);
};

/** Distance to an ellipsoid of radii `r`, near enough to march along. */
export const ellipsoid = (p: d.v3f, r: d.v3f) => {
  'use gpu';
  const a = std.length(p / r);
  const b = std.length(p / (r * r));
  return (a * (a - 1)) / std.max(b, 1e-4);
};
