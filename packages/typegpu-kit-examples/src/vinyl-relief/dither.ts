// Surface-stable 1-bit dither: dots welded to a surface that keep their size on screen, after
// runevision's Dither3D. A dot sits at each point of a square lattice in the surface's own
// coordinates. Where the lattice looks too coarse three more dots grow in each cell, one after
// the other, until they are the lattice of half the size, so the pattern splits forever

import { d, std, tgpu } from 'typegpu';

/** Where a cell's four dots sit, in the order they grow. */
const DOTS = [d.vec2f(0, 0), d.vec2f(0.5, 0.5), d.vec2f(0.5, 0), d.vec2f(0, 0.5)];
/** Which way a stretched pattern leans: 0 keeps the long side of its cells the wanted size, 1 the short. */
const LEAN = 0.42;
/** How round dots stay on a slope: 0 lies them flat on it, 1 turns them to the eye. */
const ROUND = 0.5;
/** How much sparser dots stand in the dark, where they would otherwise only shrink. */
const SPARSER = 0.22;

/**
 * The share of a pixel that dots cover on a surface whose tone is `tone`, from 0 for none to 1 for
 * all. `uv` is the surface's own coordinates with derivatives `dx` and `dy`, and `spacing` the
 * pixels between dots at full tone. `smear` stretches dots along its direction, by 1 and its length.
 */
export const dotsAt = tgpu.fn(
  [d.vec2f, d.vec2f, d.vec2f, d.f32, d.f32, d.vec2f],
  d.f32,
)((uv, dx, dy, tone, spacing, smear) => {
  'use gpu';
  // The most and the least the coordinates move in a pixel: the singular values of [dx dy]
  const sum = std.dot(dx, dx) + std.dot(dy, dy);
  const area = dx.x * dy.y - dx.y * dy.x;
  const split = std.sqrt(std.max(sum * sum - 4 * area * area, 0));
  const most = std.sqrt((sum + split) * 0.5) + 1e-9;
  const least = std.sqrt(std.max(sum - split, 0) * 0.5) + 1e-9;

  const shown = std.clamp(tone, 0.004, 1);
  const step = most ** LEAN * least ** (1 - LEAN) * spacing * shown ** -SPARSER;
  const cell = std.exp2(std.floor(std.log2(step)) + 1);
  /** Dots in a cell: from 1, when the cell is as wide as wanted, to 4 at twice that. */
  const count = (cell / step) ** 2;

  // Dots of this radius cover `shown` of the surface; past two thirds they overlap
  const radius =
    std.mix(std.sqrt(shown / Math.PI), 0.72, std.smoothstep(0.62, 1, shown)) * (step / cell);
  const at = uv / cell;
  /** Radius in pixels of a round dot of the same area. */
  const round = (radius * cell) / std.sqrt(std.max(std.abs(area), 1e-14));
  const turn = std.select(d.f32(-1), d.f32(1), area > 0) / std.max(std.abs(area), 1e-14);
  const drawn = std.length(smear);
  const along = smear / std.max(drawn, 1e-5);
  let covered = d.f32(0);
  for (const k of tgpu.unroll(std.range(4))) {
    const grown = std.sqrt(std.saturate(count - k));
    const away = std.fract(at - DOTS[k]! + 0.5) - 0.5;
    // A smeared dot is longer and as much thinner, so that it covers as much
    const long = along * std.dot(away, along);
    const off = (away - long * (drawn / (1 + drawn))) * std.sqrt(1 + drawn);
    // The same way in pixels, through the inverse of [dx dy]
    const pixels =
      d.vec2f(dy.y * off.x - dy.x * off.y, dx.x * off.y - dx.y * off.x) * (cell * turn);
    const far = std.length(pixels);
    // A dot lies on the surface, but rounder than the surface shows it on a steep slope
    const lying = std.length(off) / (radius * grown + 1e-5);
    const facing = far / (round * grown + 1e-5);
    const out = std.max(lying ** (1 - ROUND) * facing ** ROUND, 1e-3);
    const edge = ((1 - out) / out) * std.max(far, 0.5);
    covered = std.max(covered, std.saturate(edge + 0.5) * std.saturate(grown * 8));
  }
  // Where a dot is thinner than a pixel, only the nearer ink is left
  const thin = ((radius * cell) / most) ** (1 - ROUND) * round ** ROUND;
  const flat = std.smoothstep(0.3, 0.7, shown);
  return std.mix(flat, covered, std.smoothstep(0.35, 0.8, thin)) * std.saturate(tone * 60);
});
