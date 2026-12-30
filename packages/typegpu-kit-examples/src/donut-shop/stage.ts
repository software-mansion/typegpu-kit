// The light and colour that everything on the counter shares. Colours are the display's own, as an
// illustrator picks them: a shadow is a deeper hue, not less light

import { d, std } from 'typegpu';

/** Towards the lamp. */
const LAMP = std.normalize(d.vec3f(-0.42, 0.8, 0.5));

/** What the grid's target holds of a surface: its colour, and 1 plus how lit it is. */
export const painted = (base: d.v3f, normal: d.v3f, eye: d.v3f, gloss: number, open: number) => {
  'use gpu';
  const facing = std.dot(normal, LAMP);
  const lit = std.saturate(facing * 0.62 + 0.36) * (0.45 + 0.55 * open);
  const deep = base * base * d.vec3f(0.6, 0.4, 0.5) + base * d.vec3f(0.24, 0.12, 0.2);
  let color = std.mix(deep, base, std.smoothstep(0.08, 0.62, lit));
  color = std.mix(color, d.vec3f(1, 0.97, 0.9), 0.32 * std.smoothstep(0.66, 1, lit));

  const half = std.normalize(LAMP + eye);
  const shine = gloss * std.smoothstep(0.972, 0.993, std.dot(normal, half));
  color = std.mix(color, d.vec3f(1, 0.94, 0.96), shine * 0.85);
  const rim = gloss * 0.35 * std.pow(1 - std.saturate(std.dot(normal, eye)), 3);
  color = std.mix(color, d.vec3f(1, 0.93, 0.95), rim);
  return d.vec4f(std.saturate(color), 1 + std.saturate(lit * 0.9 + shine));
};
