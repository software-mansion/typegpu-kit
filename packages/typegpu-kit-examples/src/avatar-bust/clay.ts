// The shapes the busts are modelled from, as distances in head units: a head is about 2 high, x runs
// to its left ear, y up and z out of its face. Heads are modelled for x above 0 and mirrored

import { opSmoothDifference, opSmoothUnion, sdCapsule } from '@typegpu/sdf';
import { d, std, tgpu } from 'typegpu';

/** Distance to a surface at a point of a head, for x at least 0. Runs on the GPU. */
export type Sculpt = (p: d.v3f) => number;

/** An ellipsoid, exact at its surface. */
export const egg = tgpu.fn(
  [d.vec3f, d.vec3f, d.vec3f],
  d.f32,
)((p, middle, radii) => {
  'use gpu';
  const q = p - middle;
  const near = std.length(q / radii);
  const slope = std.length(q / (radii * radii));
  return (near * (near - 1)) / std.max(slope, 0.001);
});

/** A limb from `a` to `b`, `from` thick at one end and `to` at the other. */
export const limb = tgpu.fn(
  [d.vec3f, d.vec3f, d.vec3f, d.f32, d.f32],
  d.f32,
)((p, a, b, from, to) => {
  'use gpu';
  const along = b - a;
  const t = std.saturate(std.dot(p - a, along) / std.dot(along, along));
  return std.length(p - a - along * t) - std.mix(from, to, t);
});

/** Adds a lump of clay, smoothed in over `k`. */
export const press = opSmoothUnion;
/** Cuts `tool` out of `clay`, its edge rounded over `k`. */
export const carve = opSmoothDifference;
export const rod = sdCapsule;

/** Turns a point about x: positive tips its top back. */
export const pitched = tgpu.fn(
  [d.vec3f, d.f32],
  d.vec3f,
)((p, angle) => {
  'use gpu';
  const c = std.cos(angle);
  const s = std.sin(angle);
  return d.vec3f(p.x, c * p.y + s * p.z, c * p.z - s * p.y);
});

/** Turns a point about z: positive tips its top away from the middle of the face. */
export const rolled = tgpu.fn(
  [d.vec3f, d.f32],
  d.vec3f,
)((p, angle) => {
  'use gpu';
  const c = std.cos(angle);
  const s = std.sin(angle);
  return d.vec3f(c * p.x - s * p.y, s * p.x + c * p.y, p.z);
});

/** Turns a point about y: positive turns it toward the ear. */
export const yawed = tgpu.fn(
  [d.vec3f, d.f32],
  d.vec3f,
)((p, angle) => {
  'use gpu';
  const c = std.cos(angle);
  const s = std.sin(angle);
  return d.vec3f(c * p.x - s * p.z, p.y, s * p.x + c * p.z);
});

/** The height of a carved lock, 0 in its grooves and 1 along its back, by turns across it. */
export const lock = tgpu.fn(
  [d.f32],
  d.f32,
)((turns) => {
  'use gpu';
  return std.sqrt(std.abs(std.sin(turns * Math.PI)));
});

/**
 * Snail curls over a ball: their height from 0 to 1 at a direction, `size` radians wide in rows
 * round the vertical, each with a spiral drilled into it.
 */
export const curls = tgpu.fn(
  [d.vec3f, d.f32],
  d.f32,
)((toward, size) => {
  'use gpu';
  const v = std.normalize(toward);
  const row = std.asin(std.clamp(v.y, -1, 1)) / size;
  const level = std.round(row);
  const count = std.max(std.round((Math.PI * 2 * std.cos(level * size)) / size), 1);
  const across = (std.atan2(v.x, v.z) / (Math.PI * 2)) * count + level * 0.5;
  const at = d.vec2f(across - std.floor(across + 0.5), row - level) * 2;
  const r = std.length(at);
  const spiral = 0.5 + 0.5 * std.cos(std.atan2(at.y, at.x) + r * 9);
  const dome = std.sqrt(std.saturate(1 - r * r * 0.75));
  return dome * (1 - 0.35 * spiral * std.smoothstep(0.05, 0.3, r));
});
