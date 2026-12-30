// Folds a pixel of the Poincaré disk into one slice, as Coxeter's reflections do for Escher's
// Circle Limit prints, and counts the way there in whole numbers so that every slice has a name

import { d, std } from 'typegpu';
import { CIRCLE, PRIME, RADIUS, ROOT2, type Isometry, type Word } from './plane.ts';

/** Reflections before a pixel gives up. Slices that need more are far below a pixel. */
const MOST = 28;
const HALF = Math.SQRT1_2;

/** A map from the disk on the screen, and the word of the slice it leads to. */
export const Chart = d.struct({
  a: d.vec2f,
  b: d.vec2f,
  flip: d.f32,
  c0: d.vec3u,
  c1: d.vec3u,
  c2: d.vec3u,
});

/** A pixel in its slice. */
export const Spot = d.struct({
  /** Position in the triangle of `plane.ts`. */
  at: d.vec2f,
  /** Where the screen's x axis points there. */
  along: d.vec2f,
  /** -1 where the slice is a mirror image. */
  parity: d.f32,
  c0: d.vec3u,
  c1: d.vec3u,
  c2: d.vec3u,
});

export const chartOf = ({ a, b, flip }: Isometry, [c0, c1, c2]: Word) => ({
  a: d.vec2f(a[0], a[1]),
  b: d.vec2f(b[0], b[1]),
  flip: flip ? -1 : 1,
  c0: d.vec3u(...c0),
  c1: d.vec3u(...c1),
  c2: d.vec3u(...c2),
});

export const times = (p: d.v2f, q: d.v2f) => {
  'use gpu';
  return d.vec2f(p.x * q.x - p.y * q.y, p.x * q.y + p.y * q.x);
};

export const over = (p: d.v2f, q: d.v2f) => {
  'use gpu';
  return d.vec2f(p.x * q.x + p.y * q.y, p.y * q.x - p.x * q.y) / std.dot(q, q);
};

/** `z` under a chart, without folding. */
export const place = (chart: d.Infer<typeof Chart>, z: d.v2f) => {
  'use gpu';
  const p = d.vec2f(z.x, z.y * chart.flip);
  const below = times(d.vec2f(chart.b.x, -chart.b.y), p) + d.vec2f(chart.a.x, -chart.a.y);
  // The derivative of a move of the disk is 1 over the square of its denominator
  const turn = std.normalize(over(d.vec2f(1, 0), times(below, below)));
  return Spot({
    at: over(times(chart.a, p) + chart.b, below),
    along: turn,
    parity: chart.flip,
    c0: chart.c0,
    c1: chart.c1,
    c2: chart.c2,
  });
};

/** `v` mirrored across the line normal to `n`. */
const mirror = (v: d.v2f, n: d.v2f) => {
  'use gpu';
  return v - n * (2 * std.dot(v, n));
};

/** `place`, then reflections until the point is in the triangle. */
export const foldAt = (chart: d.Infer<typeof Chart>, z: d.v2f) => {
  'use gpu';
  const spot = place(chart, z);
  const centre = d.vec2f(CIRCLE[0], CIRCLE[1]);
  for (let i = 0; i < MOST; i++) {
    const p = d.vec2f(spot.at);
    const out = p - centre;
    if (p.y < 0) {
      spot.at = d.vec2f(p.x, -p.y);
      spot.along = d.vec2f(spot.along.x, -spot.along.y);
      spot.c1 = (spot.c1 + spot.c0 * ROOT2) % PRIME;
      spot.c2 = (spot.c2 + spot.c0 * ROOT2) % PRIME;
      spot.c0 = (d.vec3u(PRIME) - spot.c0) % PRIME;
    } else if (p.y > p.x) {
      spot.at = d.vec2f(p.y, p.x);
      spot.along = d.vec2f(spot.along.y, spot.along.x);
      spot.c0 = (spot.c0 + spot.c1 * ROOT2) % PRIME;
      spot.c2 = (spot.c2 + spot.c1 * ROOT2) % PRIME;
      spot.c1 = (d.vec3u(PRIME) - spot.c1) % PRIME;
    } else if (std.dot(out, out) < RADIUS * RADIUS) {
      spot.at = centre + out * ((RADIUS * RADIUS) / std.dot(out, out));
      spot.along = mirror(spot.along, std.normalize(out));
      spot.c0 = (spot.c0 + spot.c2 * ROOT2) % PRIME;
      spot.c1 = (spot.c1 + spot.c2 * ROOT2) % PRIME;
      spot.c2 = (d.vec3u(PRIME) - spot.c2) % PRIME;
    } else {
      break;
    }
    spot.parity = -spot.parity;
  }
  return spot;
};

/** A screen direction, in the slice. */
export const inSlice = (spot: d.Infer<typeof Spot>, v: d.v2f) => {
  'use gpu';
  return spot.along * v.x + d.vec2f(-spot.along.y, spot.along.x) * (v.y * spot.parity);
};

/** Hyperbolic distances to the slice's three sides, positive inside. */
export const sides = (at: d.v2f) => {
  'use gpu';
  const out = at - d.vec2f(CIRCLE[0], CIRCLE[1]);
  const scale = 1 / std.max(1 - std.dot(at, at), 1e-4);
  const sinh = d.vec3f(
    2 * at.y,
    2 * HALF * (at.x - at.y),
    (std.dot(out, out) - RADIUS * RADIUS) / RADIUS,
  );
  const s = sinh * scale;
  return std.sign(s) * std.log(std.abs(s) + std.sqrt(s * s + 1));
};

/** From `centre` to `at`, straight, with its hyperbolic length. */
export const offset = (at: d.v2f, centre: d.v2f) => {
  'use gpu';
  const below = d.vec2f(1, 0) - times(d.vec2f(centre.x, -centre.y), at);
  const p = over(at - centre, below);
  const size = std.clamp(std.length(p), 1e-5, 0.9999);
  return p * (std.log((1 + size) / (1 - size)) / size);
};
