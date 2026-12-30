import { sdRoundedBox3d } from '@typegpu/sdf';
import { d, std } from 'typegpu';
import { WALL } from './stage.ts';

// The still things in the bedroom, as distance fields

/** Where the plant stands. */
export const POT_AT = d.vec3f(2.5, 0, -1);

/** The plant's pot, hollow above its soil. */
export const pot = (p: d.v3f) => {
  'use gpu';
  const q = p - POT_AT;
  const across = std.length(q.xz);
  const wide = 0.36 + q.y * 0.14 + std.smoothstep(0.62, 0.66, q.y) * 0.03;
  const wall = std.max(across - wide, std.abs(q.y - 0.38) - 0.38) * 0.95;
  return std.max(wall, -std.max(across - wide + 0.06, 0.66 - q.y));
};

/** A pillow, leant on the headboard. */
export const linen = (p: d.v3f) => {
  'use gpu';
  const q = p - d.vec3f(-5, 0.72, -1.75);
  const t = d.vec3f(q.x, q.y * 0.94 + q.z * 0.34, q.z * 0.94 - q.y * 0.34);
  const pinch = std.dot(t.xy, t.xy);
  const puff = 0.42 * std.saturate(1.15 - (t.x * t.x) / 2.2 - (t.y * t.y) / 1.1);
  return (
    (std.length(std.max(std.abs(t) - d.vec3f(1.15, 0.72, puff * 0.6), d.vec3f())) -
      0.14 +
      pinch * 0.01) *
    0.8
  );
};

/** The headboard, upholstered in upright channels. */
export const board = (p: d.v3f) => {
  'use gpu';
  const cell = std.fract(p.x / 0.62) - 0.5;
  const puff = std.sqrt(std.max(0.25 - cell * cell, 0)) * 0.24;
  const q = p - d.vec3f(-5.4, -0.35, WALL + 0.12);
  return (sdRoundedBox3d(q, d.vec3f(3.3, 1.75, 0.26), 0.2) - puff + 0.08) * 0.85;
};

/** Two books in front of the lamp. */
export const books = (p: d.v3f) => {
  'use gpu';
  const q = p - d.vec3f(1.75, 0, 0.95);
  const a = d.vec3f(q.x * 0.96 + q.z * 0.28, q.y - 0.1, q.z * 0.96 - q.x * 0.28);
  const b = d.vec3f(q.x * 0.99 - q.z * 0.12, q.y - 0.27, q.z * 0.99 + q.x * 0.12);
  return std.min(
    sdRoundedBox3d(a, d.vec3f(0.62, 0.09, 0.42), 0.025),
    sdRoundedBox3d(b, d.vec3f(0.52, 0.07, 0.36), 0.025),
  );
};

/** A picture's frame on the wall. */
export const frame = (p: d.v3f) => {
  'use gpu';
  const q = p - d.vec3f(3.6, 3.1, WALL + 0.05);
  const outer = sdRoundedBox3d(q, d.vec3f(0.78, 0.98, 0.07), 0.02);
  const inner = std.max(std.max(std.abs(q.x) - 0.7, std.abs(q.y) - 0.9), 0.03 - q.z);
  return std.max(outer, -inner);
};
