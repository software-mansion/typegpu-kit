// Surface-stable 1-bit dither: ink dots fixed in a surface's own uv, which split and merge so they
// keep one size on screen. After Rune Skovbo Johansen's Dither3D, worked out per pixel instead of
// read from a baked 3D texture

import { d, std } from 'typegpu';

/** Places in the order of a 2 × 2 Bayer matrix. */
const order = (x: number, y: number) => {
  'use gpu';
  // (0, 0), (1, 1), (1, 0), (0, 1)
  return std.select(d.u32(3 * y), 2 - y, x === 1);
};

/**
 * When a dot joins the lattice as it grows finer: 0 to 3 for the dots of the lattice twice as
 * coarse, which are always there, then 4 to 15 spread evenly between them.
 */
const rankOf = (cell: d.v2i) => {
  'use gpu';
  const at = d.vec2u(d.vec2i(cell.x & 3, cell.y & 3));
  return d.f32(4 * order(at.x & 1, at.y & 1) + order(at.x >>> 1, at.y >>> 1));
};

/**
 * Ink at a pixel, 0 or 1 but for smooth edges.
 *
 * @param uv the surface's own coordinates, which the dots never leave
 * @param across how `uv` changes to the pixel on the right
 * @param down how `uv` changes to the pixel below
 * @param ink the share of the surface to cover, from 0 to 1
 * @param spacing pixels between dots at a middle tone
 * @param stipple 0 keeps the dots' spacing and changes their size with the tone, 1 the reverse
 */
export const dots = (
  uv: d.v2f,
  across: d.v2f,
  down: d.v2f,
  ink: number,
  spacing: number,
  stipple: number,
) => {
  'use gpu';
  // How far uv moves in a pixel along the surface's least and most squeezed directions
  const sum = std.dot(across, across) + std.dot(down, down);
  const area = across.x * down.y - across.y * down.x;
  const root = std.sqrt(std.max(sum * sum - 4 * area * area, 0));
  const wide = std.sqrt(std.max((sum + root) * 0.5, 1e-14));
  const narrow = std.max(std.abs(area) / wide, wide * 0.04);
  const perPixel = std.pow(narrow, 0.7) * std.pow(wide, 0.3);

  const tone = std.saturate(ink);
  const thin = std.pow(std.max(tone, 0.02) * 2.5, -0.5 * stipple);
  // Never under a few pixels across where the surface turns away, which would shimmer
  const wanted = std.max(perPixel * spacing * std.clamp(thin, 0.7, 2.6), wide * 2.6);
  const level = std.log2(wanted);
  const octave = std.floor(level);
  const cell = std.exp2(octave);
  // Of 16 places in the fine lattice, how many hold a dot: 16 as the octave starts, 4 as it ends
  const held = 16 * std.exp2(-2 * (level - octave));
  // Dots of this radius cover `tone` of the surface between them
  const radius = 4 * std.sqrt(tone / (Math.PI * held));

  const at = uv / cell;
  const near = std.floor(at + 0.5);
  let gap = d.f32(1e3);
  let toward = d.vec2f(1, 0);
  let size = d.f32(0);
  for (let y = -1; y <= 1; y++) {
    for (let x = -1; x <= 1; x++) {
      const place = near + d.vec2f(d.f32(x), d.f32(y));
      const grown = std.saturate(held - rankOf(d.vec2i(place)));
      const offset = at - place;
      const far = std.length(offset);
      const reach = radius * std.sqrt(grown);
      if (far - reach < gap) {
        gap = far - reach;
        toward = offset / std.max(far, 1e-5);
        size = reach;
      }
    }
  }
  const slope = std.length(d.vec2f(std.dot(toward, across), std.dot(toward, down))) / cell;
  const pixel = std.max(slope, 1e-6);
  const covered = std.saturate(0.5 - gap / pixel) * std.saturate((size / pixel) * 1.6);
  const solid = std.mix(covered, 1, std.smoothstep(0.86, 0.95, tone));
  // Nearly edge on, dots would smear into lines
  return std.mix(
    solid,
    tone,
    std.smoothstep(4.5, 11, (wide * wide) / std.max(std.abs(area), 1e-14)),
  );
};
