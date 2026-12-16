// Each vertex's paint in one number, which the pack script bakes: a swatch of the ground kit, which
// the scene colours itself, or a colour, some of it left for each building to tint

import { std } from 'typegpu';

/** The swatch of grass and leaves, which takes the row's tint, and those of water and roads. */
export const GRASS_SWATCH = 2;
export const WATER_SWATCH = 6;
export const ROAD_SWATCH = 12;

/** In the low byte, after the swatches: a colour as it is, and one the row's tint colours. */
export const PAINTED = 16;
export const TINTED = 17;

/** The paints of a mesh, whose bytes come as colours from 0 to 1. */
export const paintsOf = (color: Float32Array) =>
  new Uint32Array(Uint8Array.from(color, (byte) => Math.round(byte * 255)).buffer);

/** The sRGB colour a paint that is no swatch holds. */
export const colorOf = (paint: number) => {
  'use gpu';
  return std.unpack4x8unorm(paint).yzw;
};

/** Whether a paint is a swatch of the ground kit. */
export const isSwatch = (paint: number) => {
  'use gpu';
  return (paint & 255) < PAINTED;
};

export const isTinted = (paint: number) => {
  'use gpu';
  return (paint & 255) === TINTED;
};
