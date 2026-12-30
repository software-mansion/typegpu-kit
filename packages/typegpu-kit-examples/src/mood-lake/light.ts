import { shading } from '@typegpu/kit';
import { hexToRgb, srgbToLinear } from '@typegpu/color';
import { d, std } from 'typegpu';

/** A linear colour from its hex code. */
export const ink = (hex: string) => srgbToLinear(hexToRgb(hex));

/** Towards the sun, high behind the left shoulder of the table. */
export const SUN = std.normalize(d.vec3f(-0.5, 0.8, -0.34));
const SUNLIGHT = d.vec3f(1.3, 1.19, 1.02);
/** Light from above, and bounced off the pink table. */
const SKY = d.vec3f(0.44, 0.46, 0.55);
const BOUNCE = d.vec3f(0.46, 0.25, 0.26);
/** Two long lamps over the table, which glossy things reflect: their height, place and size. */
const LAMPS = { height: 2.6, x: -0.42, z: -1.2, half: d.vec2f(0.2, 0.42), apart: 0.62, power: 11 };

/** The table's colour, which also fills the air around it. */
export const PINK = ink('#f58fa9');

/** The share of sun at a point. */
export const sunAt = (world: d.v3f, normal: d.v3f) => {
  'use gpu';
  return shading.sunShare(shading.pointAt(world, normal));
};

/** Light on a matte surface, from the share of `sun` and of open sky that reach it. */
export const lightOn = (normal: d.v3f, sun: number, open: number) => {
  'use gpu';
  const facing = std.saturate(std.dot(normal, SUN));
  const ambient = std.mix(BOUNCE, SKY, normal.y * 0.5 + 0.5);
  return SUNLIGHT * (facing * sun) + ambient * open;
};

/** What the studio shows from `world` along `way`. */
export const studio = (world: d.v3f, way: d.v3f) => {
  'use gpu';
  const wall = std.mix(d.vec3f(0.62, 0.3, 0.36), d.vec3f(0.62, 0.72, 0.9), std.saturate(way.y));
  if (way.y < 0.1) return wall;
  const hit = world.xz + way.xz * ((LAMPS.height - world.y) / way.y);
  // The lamps stand askew, side by side
  const off = hit - d.vec2f(LAMPS.x, LAMPS.z);
  const across = d.vec2f(off.x * 0.94 + off.y * 0.34, off.y * 0.94 - off.x * 0.34);
  const first = std.length(std.max(std.abs(across) - LAMPS.half, d.vec2f()));
  const beside = across - d.vec2f(LAMPS.apart, 0);
  const second = std.length(std.max(std.abs(beside) - LAMPS.half * d.vec2f(0.4, 1), d.vec2f()));
  const lamp = std.smoothstep(0.07, 0.03, std.min(first, second));
  return wall + d.vec3f(1, 0.98, 0.94) * (lamp * LAMPS.power);
};

/** The sun's own mirror image, on a surface of the given sharpness. */
export const glint = (normal: d.v3f, view: d.v3f, sharp: number) => {
  'use gpu';
  const half = std.normalize(view + SUN);
  return SUNLIGHT * std.saturate(std.dot(normal, half)) ** sharp;
};

/** A painted wooden thing with a satin coat, where `sun` of the sun and `open` of the sky reach. */
export const coated = (
  color: d.v3f,
  world: d.v3f,
  normal: d.v3f,
  view: d.v3f,
  sun: number,
  open: number,
  gloss: number,
) => {
  'use gpu';
  const facing = std.saturate(std.dot(normal, view));
  const fresnel = 0.03 + 0.4 * (1 - facing) ** 5;
  const mirrored = std.reflect(view * -1, normal);
  return (
    color * lightOn(normal, sun, open) +
    glint(normal, view, d.f32(60)) * (sun * gloss * 0.5) +
    std.min(studio(world, mirrored), d.vec3f(2)) * (fresnel * gloss * open)
  );
};

/** A painted thing in whatever shadow falls on it. */
export const painted = (
  color: d.v3f,
  world: d.v3f,
  normal: d.v3f,
  view: d.v3f,
  open: number,
  gloss: number,
) => {
  'use gpu';
  return coated(color, world, normal, view, sunAt(world, normal), open, gloss);
};
