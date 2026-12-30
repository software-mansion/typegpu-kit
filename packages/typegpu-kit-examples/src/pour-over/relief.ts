import { hexToRgb, srgbToLinear } from '@typegpu/color';
import { d, std } from 'typegpu';

// The filter's shape, shared by the water, the picture and the things that float in it. World
// units: the bed of grounds is a disc of radius 1 whose dry top lies at y = 0

/** Half the width of the square the water's cells cover. */
export const HALF = 1.5;
/** Height the paper gains for each unit away from the middle. */
export const SLOPE = 1.35;
/** Height of the paper's rim over the dry bed, and its radius there. */
export const RIM = 0.62;
export const RIM_RADIUS = 1 + RIM / SLOPE;
/** Height the bed rises to in the middle when it blooms. */
export const PUFF = 0.23;
/** Height of the coarse grains that the water has to run between. */
export const GRAIN = 0.02;
/** Unit vector towards the sun, behind the filter and to the left. */
export const SUN = std.normalize(d.vec3f(-0.5, 0.8, -0.52));

/** Converts an sRGB hex colour to linear light. */
export const hex = (rgb: number) => srgbToLinear(hexToRgb(rgb));

/** Texture coordinates of a place on the ground. */
export const uvOf = (place: d.v2f) => {
  'use gpu';
  return place / (2 * HALF) + 0.5;
};

/** Height of the paper cone's inside at a place. */
export const paperAt = (place: d.v2f) => {
  'use gpu';
  return (std.length(place) - 1) * SLOPE;
};

/** How far the bloom lifts the bed, from the grounds' wetness and the gas left in them. */
export const puffOf = (wet: number, gas: number, place: d.v2f) => {
  'use gpu';
  const away = std.saturate(std.length(place));
  const swell = std.smoothstep(0.08, 0.85, wet) * std.smoothstep(0, 0.9, gas);
  return PUFF * swell * (1 - away * away * away);
};

/** Share of the sun that clears the paper's rim at a point inside the filter. */
export const overRim = (point: d.v3f) => {
  'use gpu';
  const at = point.xz + SUN.xz * (std.max(0, RIM - point.y) / SUN.y);
  const soft = 0.02 + 0.16 * std.max(0, RIM - point.y);
  return std.smoothstep(soft, -soft, std.length(at) - RIM_RADIUS);
};
