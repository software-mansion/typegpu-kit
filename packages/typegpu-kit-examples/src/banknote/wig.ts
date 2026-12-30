// What the sitter wears on its head: a powdered wig, the ribbon on its tail and a very small hat

import { opSmoothUnion, sdSphere } from '@typegpu/sdf';
import { d, std } from 'typegpu';

/** Height past which the hat is out of the picture. */
export const HATLESS = 2;
/** Where the hat sits on the wig, and the way it stands there. */
const HAT = { at: d.vec3f(-0.45, 1.17, 0.02), up: std.normalize(d.vec3f(-0.38, 0.92, 0.08)) };
/** The wig's rolls: the middle of the top one, the drop to the next, and their size. */
const ROLL = { top: d.vec3f(1.03, 0.3, -0.3), drop: 0.42, radius: 0.205, half: 0.12 };

export const ellipsoid = (p: d.v3f, radii: d.v3f) => {
  'use gpu';
  const near = std.length(p / radii);
  return (near * (near - 1)) / std.max(std.length(p / (radii * radii)), 1e-4);
};

export const hair = (w: d.v3f) => {
  'use gpu';
  // Waves pressed in with an iron, across the way it is combed
  const wave = std.sin(std.length(w - d.vec3f(0, 0.1, 0.3)) * 26) * 0.016;
  const crown = ellipsoid(w - d.vec3f(0, 0.36, -0.42), d.vec3f(1.04, 0.86, 0.74));
  // Combed up high from the brow
  const front = ellipsoid(w - d.vec3f(0, 0.84, -0.14), d.vec3f(0.84, 0.48, 0.44));
  return opSmoothUnion(crown, front, 0.16) + wave;
};

/** The wig's tail, down the back of the neck. */
export const tail = (w: d.v3f) => {
  'use gpu';
  const wave = std.sin(w.y * 24) * 0.012;
  return ellipsoid(w - d.vec3f(0, -0.46, -1.02), d.vec3f(0.17, 0.5, 0.16)) + wave;
};

/** The ribbon tied round the tail. */
export const bow = (w: d.v3f) => {
  'use gpu';
  const m = d.vec3f(std.abs(w.x), w.y + 0.12, w.z + 1.13);
  const wide = std.abs(m.y - m.x * 0.12) - 0.05 - m.x * 0.34;
  const loop = std.max(std.abs(m.x - 0.21) - 0.17, wide, std.abs(m.z + m.x * 0.15) - 0.05);
  // Two ends hang from the knot
  const fallen = std.abs(m.x - 0.05 + m.y * 0.32) - 0.055;
  const ends = std.max(fallen, std.abs(m.y + 0.26) - 0.24, std.abs(m.z + 0.02) - 0.025);
  return std.min(loop, ends, sdSphere(m, 0.1)) * 0.8 - 0.012;
};

/** `w` on the hat: how high above its brim, and how far from its middle line. */
export const onHat = (w: d.v3f, lifted: number) => {
  'use gpu';
  const q = w - HAT.at;
  const height = std.dot(q, HAT.up);
  return d.vec2f(height - lifted, std.length(q - HAT.up * height));
};

/** A very small hat. */
export const hat = (w: d.v3f, lifted: number) => {
  'use gpu';
  const q = onHat(w, lifted);
  const brim = std.max(std.abs(q.x) - 0.012, q.y - 0.28);
  const crown = std.max(q.y - 0.15 - q.x * 0.1, std.abs(q.x - 0.18) - 0.18);
  return std.min(brim, crown) * 0.95 - 0.012;
};

/** `w` from the middle of the nearest roll, as if on the right side. */
export const toRoll = (w: d.v3f) => {
  'use gpu';
  const from = d.vec3f(std.abs(w.x), w.y, w.z) - ROLL.top;
  const row = std.clamp(std.round(-from.y / ROLL.drop), 0, 2);
  return from + d.vec3f(row * -0.03, row * ROLL.drop, 0);
};

export const rolls = (w: d.v3f) => {
  'use gpu';
  const q = toRoll(w);
  const along = std.max(std.abs(q.z) - ROLL.half, 0);
  const round = std.length(q.xy);
  return std.length(d.vec2f(round, along)) - ROLL.radius;
};
