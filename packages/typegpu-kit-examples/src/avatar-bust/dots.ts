// Surface-stable 1-bit dither, after runevision's Dither3D: dots that sit at fixed points of a
// surface, keep their size on the screen, and split in four as the surface nears or brightens

import { d, std } from 'typegpu';

/** Where a surface point lies on the lattice of dots, and how far a pixel's step moves it there. */
export const Footing = d.struct({
  at: d.vec2f,
  /** Lattice units a pixel to the right and a pixel down. */
  right: d.vec2f,
  down: d.vec2f,
});

/** Lattice units from the middle of a cube face to its edge: a power of two, so dots meet there. */
const FACE = 64;

/** The angles along the cube face `axis` toward `v`, which run on over the face's edges. */
const faceOf = (v: d.v3f, axis: number) => {
  'use gpu';
  let slope = d.vec2f(v.x / v.z, v.y / v.z);
  if (axis === 0) {
    slope = d.vec2f(v.z / v.x, v.y / v.x);
  } else if (axis === 1) {
    slope = d.vec2f(v.x / v.y, v.z / v.y);
  }
  return std.atan(slope) * ((4 / Math.PI) * FACE);
};

/**
 * Lays a cube's faces over the directions from a model's middle, so a rounded model's dots are
 * spaced evenly and rows run on from face to face. `right` and `down` are how far the point moves
 * over the surface from one pixel to the next.
 */
export const wrapped = (p: d.v3f, right: d.v3f, down: d.v3f) => {
  'use gpu';
  const size = std.abs(p);
  let axis = d.u32(2);
  if (size.x > size.z && size.x > size.y) {
    axis = 0;
  } else if (size.y > size.z) {
    axis = 1;
  }
  const at = faceOf(p, axis);
  return Footing({
    at,
    right: faceOf(p + right, axis) - at,
    down: faceOf(p + down, axis) - at,
  });
};

/** How wide a dot is over the space between dots, at a brightness: its area, then filling in. */
const fillOf = (light: number) => {
  'use gpu';
  return std.sqrt(light / Math.PI) + 0.155 * std.smoothstep(0.6, 1, light);
};

/**
 * How much of a pixel the light dots cover, for `radius` pixels a dot. Each axis picks the power
 * of two that keeps its dots apart, and every other row grows in between as the next one nears.
 */
export const dotted = (footing: d.Infer<typeof Footing>, light: number, radius: number) => {
  'use gpu';
  if (light < 0.012) {
    return 0;
  }
  if (light > 0.985) {
    return 1;
  }
  // Pixels from one lattice point to the next, along each axis
  const turn = footing.right.x * footing.down.y - footing.down.x * footing.right.y;
  const flip = std.select(d.f32(-1), d.f32(1), turn >= 0) / std.max(std.abs(turn), 1e-9);
  const along = d.vec2f(footing.down.y, -footing.right.y) * flip;
  const up = d.vec2f(-footing.down.x, footing.right.x) * flip;
  const pixels = d.vec2f(std.length(along), std.length(up));
  const square = std.clamp(std.abs(flip) / (pixels.x * pixels.y), 0.25, 1);

  const apart = radius / fillOf(light) / std.sqrt(square);
  const level = std.log2(d.vec2f(apart) / pixels);
  const grid = std.exp2(std.floor(level));
  const between = std.exp2(1 - std.fract(level)) - 1;

  const cell = footing.at / grid;
  const nearest = std.round(cell);
  let covered = d.f32(0);
  for (let j = -1; j <= 1; j++) {
    for (let i = -1; i <= 1; i++) {
      const point = nearest + d.vec2f(d.f32(i), d.f32(j));
      const odd = std.abs(point - std.round(point / 2) * 2);
      const grown = std.mix(d.vec2f(1), between, odd);
      const away = (point - cell) * grid;
      const distance = std.length(along * away.x + up * away.y);
      covered = std.max(covered, radius * std.sqrt(grown.x * grown.y) - distance + 0.5);
    }
  }
  return std.saturate(covered);
};
