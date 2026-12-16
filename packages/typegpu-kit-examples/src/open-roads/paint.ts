// Each vertex's paint in one number, baked by the pack script: a swatch index (< 16), a direct sRGB
// colour (PAINTED), or one multiplied by the instance tint (TINTED)

export const GRASS_SWATCH = 2;
export const WATER_SWATCH = 6;
export const ROAD_SWATCH = 12;
export const PAINTED = 16;
export const TINTED = 17;

/** The paints of a mesh, whose bytes come as colours from 0 to 1. */
export const paintsOf = (color: Float32Array) =>
  new Uint32Array(Uint8Array.from(color, (byte) => Math.round(byte * 255)).buffer);
