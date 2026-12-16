// Each vertex's paint in one number: a swatch of the ground kit, which the scene colours itself, or
// a colour baked from another kit's texture, some of it left for each building to tint

import { linearToSrgb } from '@typegpu/color';
import { d, std } from 'typegpu';
import type { Model } from '../models.ts';
import { swatchOf } from './rules.ts';

/** The swatch of grass and leaves, which takes the row's tint. */
export const GRASS_SWATCH = 2;

/** In the low byte, after the swatches: a colour as it is, and one the row's tint colours. */
const PAINTED = 16;
const TINTED = 17;

/** Below this, in tiles, the green of a house is its hedges rather than its roof. */
const EAVES = 0.2;
/** How much greener a colour is than red and blue to be a house's roof. */
const MINT = 1.15;

/** The paint of each vertex of a model's mesh. Houses have their roofs tinted, rocks all of them. */
export function paintsOf(mesh: Model['meshes'][number], name: string) {
  const house = name.startsWith('house-');
  const desert = /^(palm|cactus)/.test(name);
  const { uvs, positions, extra } = mesh;
  return Uint32Array.from({ length: positions.length / 3 }, (_, i) => {
    if (name === 'rocks') return GRASS_SWATCH;
    if (!extra?.color) return swatchOf(uvs[i * 2]);
    const [red, green, blue] = extra.color.subarray(i * 4);
    const [r, g, b] = linearToSrgb(d.vec3f(red, green, blue));
    const mint = house && g > r * MINT && g > b * MINT;
    const roof = mint && positions[i * 3 + 1] > EAVES;
    let shown = [r, g, b];
    if (roof) shown = [g, g, g];
    else if (mint) shown = [g * 0.6, g * 0.78, g * 0.36];
    else if (desert && g > r) shown = [g * 0.5, g * 0.72, g * 0.3];
    const [x, y, z] = shown.map((c) => Math.round(Math.min(c, 1) * 255));
    return ((x << 24) | (y << 16) | (z << 8) | (roof ? TINTED : PAINTED)) >>> 0;
  });
}

/** The sRGB colour a paint that is no swatch holds. */
export const colorOf = (paint: number) => {
  'use gpu';
  return std.unpack4x8unorm(paint).wzy;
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
