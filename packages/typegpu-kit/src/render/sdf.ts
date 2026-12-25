/**
 * Draws the shapes of `@typegpu/sdf`, or any 2D distance of your own, with smooth edges at every
 * size: on a quad, a mesh or a whole picture.
 *
 * @module
 */

import { d, std } from 'typegpu';

/** Returns how much one pixel changes `distance`. */
const perPixel = (distance: number) => {
  'use gpu';
  return std.max(std.length(d.vec2f(std.dpdx(distance), std.dpdy(distance))), 1e-6);
};

/**
 * Returns the share of the pixel inside a shape, from the distance to its edge, negative inside.
 * Multiply a premultiplied colour by it. Call it outside branches, in a fragment shader.
 */
export const fill = (distance: number) => {
  'use gpu';
  return std.saturate(0.5 - distance / perPixel(distance));
};

/**
 * Returns the share of the pixel in a band inside a shape's edge, `width` wide in the units of
 * `distance`. Add to `distance` to move the band inwards. Call it where you call `fill`.
 */
export const stroke = (distance: number, width: number) => {
  'use gpu';
  const pixel = perPixel(distance);
  return (
    std.saturate(0.5 - distance / pixel) - std.saturate(0.5 - (distance + d.f32(width)) / pixel)
  );
};
