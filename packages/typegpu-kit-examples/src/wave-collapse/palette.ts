// What the pieces are made of. The models share one palette of flat swatches, so a swatch's number
// is all a pixel needs: its colour here, and ripples where it is water

import { materials, shading } from '@typegpu/kit';
import { srgbToLinear } from '@typegpu/color';
import { perlin2d } from '@typegpu/noise';
import { d, std, tgpu } from 'typegpu';
import { WATER_SWATCH } from './rules.ts';

/** Seconds, for the ripples. */
export const clock = tgpu.accessor(d.f32);

/** An sRGB colour and how rough it is. */
const paint = (hex: number, roughness = 0.85) => {
  const rgb = d.vec3f((hex >>> 16) & 255, (hex >>> 8) & 255, hex & 255).div(255);
  return d.vec4f(srgbToLinear(rgb), roughness);
};

/** Colour by swatch, in the order of the kit's texture. Those no model here uses are grey. */
const SWATCHES = tgpu.const(
  d.arrayOf(d.vec4f, 16),
  Array.from({ length: 16 }, (_, swatch) => {
    switch (swatch) {
      case 0: // paths, trunks and rocks
        return paint(0xa8714f);
      case 2: // grass and leaves
        return paint(0x7a9d4a);
      case 4: // kerbs
        return paint(0xd8cab4);
      case 5:
        return paint(0xefeff2);
      case WATER_SWATCH:
        return paint(0x2f7fa3, 0.14);
      case 8: // sand
        return paint(0xe2c68c);
      case 10: // road markings
        return paint(0xf0eee6);
      case 12: // roads
        return paint(0x434a60, 0.7);
      default:
        return paint(0x9a9aa2);
    }
  }),
);
const GRASS_SWATCH = 2;

/** What a cell glows with while it has yet to decide. */
const GHOST = srgbToLinear(d.vec3f(0.35, 0.78, 1));

/** Ripples as noise cells per tile, their drift in tiles a second and how far they tilt the water. */
const RIPPLES = { scale: 2.3, drift: 0.22, tilt: 0.09 };
/** How much the grass varies, over noise cells this many per tile. */
const MOTTLE = { scale: 0.16, strength: 0.16 };

/** The light a piece sends to the eye from a point on it. */
export const litBy = (world: d.v3f, meshNormal: d.v3f, swatch: number, ghost: number) => {
  'use gpu';
  const paintAt = SWATCHES.$[swatch];
  let color = d.vec3f(paintAt.xyz);
  let normal = std.normalize(meshNormal);

  if (swatch === WATER_SWATCH) {
    const at = world.xz * RIPPLES.scale;
    const drift = clock.$ * RIPPLES.drift * RIPPLES.scale;
    const tilt = d.vec2f(
      perlin2d.sample(at + d.vec2f(drift, 0)),
      perlin2d.sample(at.yx + d.vec2f(7.3, drift)),
    );
    normal = std.normalize(normal + d.vec3f(tilt.x, 0, tilt.y) * RIPPLES.tilt);
  } else if (swatch === GRASS_SWATCH) {
    // Higher ground is paler
    const mottle = perlin2d.sample(world.xz * MOTTLE.scale) * MOTTLE.strength;
    color = color * (1 + mottle + std.saturate(world.y - 0.18) * 0.35);
  }

  const material = materials.glossy(std.mix(color, GHOST, ghost * 0.7), paintAt.w);
  material.emission = GHOST * (ghost * 0.35);
  return shading.shade(material, shading.pointAt(world, normal));
};
