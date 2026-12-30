import { sdDisk } from '@typegpu/sdf';
import { d, std } from 'typegpu';

/** Coverage of a pixel `pixel` wide at signed distance `distance`. */
export const cover = (distance: number, pixel: number) => {
  'use gpu';
  return std.saturate(0.5 - distance / pixel);
};

/** Distance to an ellipse, exact enough near its edge; after Quilez. */
export const ellipse = (p: d.v2f, radii: d.v2f) => {
  'use gpu';
  const near = std.length(p / radii);
  const slope = std.length(p / (radii * radii));
  return (near * (near - 1)) / std.max(slope, 1e-4);
};

/**
 * Distance to a stroke `half` wide each way and `thick` thick, bent into a parabola whose ends
 * rise by `bend`.
 */
export const arc = (p: d.v2f, half: number, bend: number, thick: number) => {
  'use gpu';
  const x = std.clamp(p.x, -half, half);
  const n = x / half;
  const slope = (2 * bend * n) / half;
  const across = (p.y - bend * n * n) / std.sqrt(1 + slope * slope);
  return std.length(d.vec2f(p.x - x, across)) - thick;
};

/** Distance to an upright heart about `size` across each way from its middle. */
export const heart = (p: d.v2f, size: number) => {
  'use gpu';
  const q = d.vec2f(std.abs(p.x), p.y) / size;
  const lobe = sdDisk(q - d.vec2f(0.45, 0.32), 0.55);
  // The two straight sides, down to the point
  const side = std.dot(q - d.vec2f(0, -1), d.vec2f(0.75, -0.66));
  const point = std.max(side, std.max(q.y - 0.02, -1 - q.y));
  return std.min(lobe, point) * size;
};
