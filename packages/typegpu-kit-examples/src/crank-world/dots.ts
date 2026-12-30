import { d, std } from 'typegpu';

/** A surface's place in the dots' lattice, and how that place moves from one pixel to the next. */
export const Mapped = d.struct({ at: d.vec2f, dx: d.vec2f, dy: d.vec2f });
type Mapped = d.InferGPU<typeof Mapped>;

/**
 * Returns the share of the pixel that dots cover when they cover `share` of the surface.
 *
 * The dots stand on a lattice fixed to the surface. Wherever a cell grows to four dots' worth of
 * screen it splits: three new dots swell in its middle and along its edges, one after the other,
 * and the finer lattice they complete takes over. So the dots stay put on a surface that moves,
 * keep `spacing` pixels between them at any distance, and cover exactly `share` all the way.
 */
export const dotted = (place: Mapped, share: number, spacing: number) => {
  'use gpu';
  const dx = place.dx;
  const dy = place.dy;
  const turned = dx.x * dy.y - dx.y * dy.x;
  const area = std.max(std.abs(turned), 1e-10);
  const inverse = std.select(d.f32(-1), d.f32(1), turned >= 0) / area;
  // The lattice whose cell holds `count` dots, from one up to but not including four
  const perDot = area * spacing * spacing;
  const cell = std.exp2(std.ceil(std.log2(perDot) * 0.5));
  const count = (cell * cell) / perDot;

  // Half a cell apart: the cell's corner, and the three points it splits into
  const fine = (place.at / cell) * 2;
  const near = std.floor(fine + 0.5);
  // Past the point where neighbours touch, grow faster so a full share leaves no gap
  const s2 = share * share;
  const most = (share + 0.9 * s2 * s2 * s2) / Math.PI;
  const flattened = std.inverseSqrt(area);
  let cover = d.f32(-1);
  for (const j of std.range(-1, 2)) {
    for (const i of std.range(-1, 2)) {
      const point = near + d.vec2f(i, j);
      const odd = std.fract(point * 0.5) * 2;
      // The middle first, then the two edges
      const rank = odd.x * 2 + odd.y * 3 - odd.x * odd.y * 4;
      const grown = std.saturate(count - rank);
      const radius = spacing * std.sqrt(grown * most);
      const off = (point - fine) * (cell * 0.5);
      const pixels = d.vec2f(dy.y * off.x - dy.x * off.y, dx.x * off.y - dx.y * off.x) * inverse;
      // Halfway between a dot round on the screen, which would run into its neighbours where the
      // surface turns away, and one round on the surface, which would thin to a line
      const across = std.sqrt(std.length(pixels) * std.length(off) * flattened);
      cover = std.max(cover, std.min(radius - across, radius * 2 - 0.5));
    }
  }
  return std.saturate(cover + 0.5);
};

const signs = (p: d.v3f) => {
  'use gpu';
  return std.select(d.vec3f(-1), d.vec3f(1), std.ge(p, d.vec3f()));
};

/**
 * Unfolds a direction onto a square, as an octahedron. `side` holds the signs of the octant to
 * stay in, so the steps to neighbouring pixels cross no fold. Lattice points mirror across the
 * square's edges, so the dots join up there.
 */
const unfold = (p: d.v3f, side: d.v3f) => {
  'use gpu';
  const flat = p / std.dot(p, side);
  if (side.y >= 0) return d.vec2f(flat.xz);
  return (1 - flat.zx * side.zx) * side.xz;
};

/** Maps a round thing by the direction from its middle, without a seam or a pole. */
export const mapRound = (p: d.v3f, dx: d.v3f, dy: d.v3f) => {
  'use gpu';
  const side = signs(p);
  const at = unfold(p, side);
  return Mapped({ at, dx: unfold(p + dx, side) - at, dy: unfold(p + dy, side) - at });
};

/** Maps a flat thing by the axis its face looks along. */
export const mapFlat = (p: d.v3f, dx: d.v3f, dy: d.v3f, normal: d.v3f) => {
  'use gpu';
  const n = std.abs(normal);
  if (n.y >= n.x && n.y >= n.z) return Mapped({ at: p.xz, dx: dx.xz, dy: dy.xz });
  if (n.x >= n.z) return Mapped({ at: p.zy, dx: dx.zy, dy: dy.zy });
  return Mapped({ at: p.xy, dx: dx.xy, dy: dy.xy });
};

/** Maps a thing turned round the y axis: a power of two of cells round it, so they meet. */
export const mapTurned = (p: d.v3f, dx: d.v3f, dy: d.v3f) => {
  'use gpu';
  const r2 = std.max(std.dot(p.xz, p.xz), 1e-8);
  const around = std.exp2(std.round(std.log2(Math.PI * 2 * std.sqrt(r2)))) / (Math.PI * 2);
  const at = d.vec2f(std.atan2(p.z, p.x) * around, p.y);
  const turn = around / r2;
  return Mapped({
    at,
    dx: d.vec2f((p.x * dx.z - p.z * dx.x) * turn, dx.y),
    dy: d.vec2f((p.x * dy.z - p.z * dy.x) * turn, dy.y),
  });
};
