// Distances and turns the figures are built from

import { d, std } from 'typegpu';

/** `v` turned by `angle`. */
export const spun = (v: d.v2f, angle: number) => {
  'use gpu';
  const c = std.cos(angle);
  const s = std.sin(angle);
  return d.vec2f(v.x * c - v.y * s, v.x * s + v.y * c);
};

export const turnY = (p: d.v3f, angle: number) => {
  'use gpu';
  const v = spun(p.xz, angle);
  return d.vec3f(v.x, p.y, v.y);
};

export const turnX = (p: d.v3f, angle: number) => {
  'use gpu';
  return d.vec3f(p.x, spun(p.yz, angle));
};

export const turnZ = (p: d.v3f, angle: number) => {
  'use gpu';
  return d.vec3f(spun(p.xy, angle), p.z);
};

/** Distance to a capsule from `a` to `b` whose radius goes from `ra` to `rb`. */
export const capsule = (p: d.v3f, a: d.v3f, b: d.v3f, ra: number, rb: number) => {
  'use gpu';
  const along = b - a;
  const from = p - a;
  const h = std.saturate(std.dot(from, along) / std.dot(along, along));
  // Eased, so one runs into the next without a crease
  return std.length(from - along * h) - std.mix(ra, rb, h * h * (3 - 2 * h));
};

/** Distance to an ellipsoid, close enough to march. */
export const blob = (p: d.v3f, radii: d.v3f) => {
  'use gpu';
  const share = std.length(p / radii);
  return (share * (share - 1)) / std.max(std.length(p / (radii * radii)), 1e-4);
};
