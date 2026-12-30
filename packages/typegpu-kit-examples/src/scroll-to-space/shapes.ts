import { d, std } from 'typegpu';
import { Skin, type Shape } from './props.ts';

export const CREAM = d.vec3f(0.86, 0.8, 0.68);
export const INK = d.vec3f(0.022, 0.03, 0.05);
export const CORAL = d.vec3f(0.85, 0.16, 0.07);

/** How a prop looks, apart from when it is seen. */
export type Look = Omit<Shape, 'shown'>;

export const turned = (p: d.v2f, angle: number) => {
  'use gpu';
  const c = std.cos(angle);
  const s = std.sin(angle);
  return d.vec2f(p.x * c + p.y * s, p.y * c - p.x * s);
};

/** A bound on the distance to an ellipsoid, close enough to march. */
export const egg = (p: d.v3f, radius: d.v3f) => {
  'use gpu';
  const a = std.length(p / radius);
  const b = std.length(p / (radius * radius));
  return (a * (a - 1)) / std.max(b, 1e-4);
};

/** A plain surface, from chalk to enamel by `gloss`. */
export const matte = (color: d.v3f, gloss: number) => {
  'use gpu';
  return Skin({ color, gloss, glow: d.vec3f(), alpha: 1 });
};
