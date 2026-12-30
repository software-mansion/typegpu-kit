// Surface-stable 1-bit dither: ink dots on a lattice fixed to a surface's own coordinates, at one
// size on screen. As a surface comes nearer, new dots grow between the old ones, which stay put.
// The idea is runevision's Dither3D; this one finds its dots without a texture

import { d, std, tgpu } from 'typegpu';

/** Ranks the four dots of a 2 × 2 cell so that each half spreads evenly. */
const quarter = (x: number, y: number) => {
  'use gpu';
  // (0,0) 0, (1,1) 1, (1,0) 2, (0,1) 3
  return (x ^ y) * (2 + y) + (x & y);
};

/**
 * When the lattice point `at` gets its dot, from 0 for the first in a 4 × 4 cell to 15 for the
 * last. The first four are the points of the lattice twice as wide.
 */
const rankOf = (at: d.v2i) => {
  'use gpu';
  const cell = d.vec2u(at + 65_536);
  return d.f32(
    quarter(cell.x & 1, cell.y & 1) * 4 + quarter((cell.x >>> 1) & 1, (cell.y >>> 1) & 1),
  );
};

/** Radius of dots that cover `ink` of a lattice with cells 1 wide, where they overlap past π/4. */
const radiusOf = (ink: number) => {
  'use gpu';
  const apart = std.sqrt(std.min(ink, 0.785) / Math.PI);
  return apart + std.saturate((ink - 0.785) / 0.215) ** 1.5 * 0.215;
};

/** Pixels a step of 1 along `along` in surface coordinates is worth, given their derivatives. */
const perPixel = (along: d.v2f, dx: d.v2f, dy: d.v2f) => {
  'use gpu';
  return std.length(d.vec2f(std.dot(along, dx), std.dot(along, dy)));
};

/** Coverage from 0 to 1 of the dots at `uv`, for the share `ink` of the surface to cover. */
const dots = tgpu.fn(
  [d.vec2f, d.vec2f, d.vec2f, d.f32, d.f32, d.f32],
  d.f32,
)((uv, dx, dy, ink, spacing, grow) => {
  'use gpu';
  // The least and most a pixel steps over the surface, the singular values of its derivatives
  const sum = std.dot(dx, dx) + std.dot(dy, dy);
  const det = dx.x * dy.y - dx.y * dy.x;
  const root = std.sqrt(std.max(sum * sum - 4 * det * det, 0));
  const most = std.sqrt((sum + root) * 0.5);
  const least = std.max(std.sqrt(std.max((sum - root) * 0.5, 0)), most * 0.06);
  // Between the two, so dots seen edge-on neither crowd nor stretch apart
  const step = std.sqrt(least * std.sqrt(least * most));

  const tone = std.clamp(ink, 0.0005, 1);
  const wide = std.max(step, 1e-7) * spacing * tone ** (-0.5 * (1 - grow));
  const level = std.log2(wide);
  const cell = std.exp2(std.floor(level));
  /** Share of the lattice's points with a dot, from all to the quarter of the next level. */
  const share = std.exp2(-2 * std.fract(level)) * 16;
  const radius = radiusOf(tone) * wide;

  const near = std.round(uv / cell);
  let covered = d.f32(0);
  for (const y of tgpu.unroll([-1, 0, 1])) {
    for (const x of tgpu.unroll([-1, 0, 1])) {
      const point = near + d.vec2f(x, y);
      const grown = std.saturate(share - rankOf(d.vec2i(point)));
      const away = uv - point * cell;
      const far = std.max(std.length(away), 1e-9);
      const pixel = std.max(perPixel(away / far, dx, dy), 1e-9);
      // A dot starts from nothing, so a point without one leaves no speck
      const edge = std.saturate((radius * std.sqrt(grown) - far) / pixel + 0.5);
      covered = std.max(covered, edge * std.saturate(grown * 8));
    }
  }
  return covered;
});

/** Ink past which the dots are paper on ink rather than ink on paper. */
const TURN = 0.74;

/**
 * Coverage from 0 to 1 of the ink at `uv` on a surface, for the share `ink` of it to cover: ink
 * dots on light tones, holes in the ink on dark ones.
 *
 * @param dx change of `uv` to the next pixel across, from `dpdx`
 * @param dy change of `uv` to the next pixel down, from `dpdy`
 * @param spacing pixels between dots where they are densest
 * @param grow 0 keeps every dot one size and spreads them for light tones; 1 keeps them as dense
 * and shrinks them
 */
export const inkAt = tgpu.fn(
  [d.vec2f, d.vec2f, d.vec2f, d.f32, d.f32, d.f32],
  d.f32,
)((uv, dx, dy, ink, spacing, grow) => {
  'use gpu';
  const dark = ink > TURN;
  const covered = dots(uv, dx, dy, std.select(ink, 1 - ink, dark), spacing, grow);
  return std.select(covered, 1 - covered, dark);
});
