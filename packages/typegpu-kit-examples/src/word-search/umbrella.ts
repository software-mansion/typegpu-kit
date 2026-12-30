// UMBRELLA: eight gores that pop open against a shower

import { d, std } from 'typegpu';
import { pose, type Creature, type Pose } from './figures.ts';
import { capsule, turnX, turnY, turnZ } from './shapes.ts';

const [CLOTH, WOOD, RAIN] = [0, 1, 2];

/** How an umbrella is held, as `field` reads it. */
export const umbrellaPose = (held: {
  open: number;
  spin: number;
  lean: number;
  /** How hard it rains on it. */
  rain: number;
}): Pose => ({ a: [held.open, held.spin, held.lean, held.rain], b: [0, 0, 0, 0] });

/** Keeps `share` of the rain off a pose. */
export const sheltered = ({ a: [open, spin, lean, rain], b }: Pose, share: number): Pose => ({
  a: [open, spin, lean, rain * (1 - share)],
  b,
});

const own = (p: d.v3f) => {
  'use gpu';
  let q = p - d.vec3f(0, -0.02, 0);
  q = turnZ(q, pose.$.a.z);
  q = turnX(q, -0.42);
  return turnY(q, pose.$.a.y);
};

const field = (p: d.v3f) => {
  'use gpu';
  const open = pose.$.a.x;
  const q = own(p);
  const r = std.length(q.xz);
  const angle = std.atan2(q.z, q.x);
  // Between ribs the edge is cut up in an arc, and the cloth sags
  const between = std.abs(std.cos(angle * 4));
  const wide = std.mix(0.13, 0.86, open);
  const tall = std.mix(0.95, 0.42, open);
  const share = r / wide;
  const top = 0.6;
  const sag = (1 - between) * 0.045 * share * open;
  const lie = top - tall * std.pow(share, std.mix(1.1, 2.1, open)) - sag;
  const steep = (tall * 2 * share) / wide;
  let cloth = (std.abs(q.y - lie) - 0.022) / std.sqrt(1 + steep * steep);
  cloth = std.max(cloth, (r - wide * (1 - (1 - between) * 0.1)) * 0.8);

  let wood = capsule(q, d.vec3f(0, 0.72, 0), d.vec3f(0, -0.72, 0), 0.026, 0.03);
  // The J it stands on
  const hook = d.vec2f(std.length(q.xy - d.vec2f(0.12, -0.72)) - 0.12, q.z);
  wood = std.min(wood, std.max(std.length(hook) - 0.045, q.y + 0.72));
  let near = d.vec2f(cloth * 0.7, CLOTH);
  if (wood < near.x) near = d.vec2f(wood, WOOD);

  // Drops, one to each square of a lattice that falls
  const rain = pose.$.a.w;
  if (rain > 0) {
    const fall = d.vec2f(p.x + p.y * 0.12, p.y + pose.$.time * 2.6);
    const lattice = d.vec2f(0.4, 0.95);
    const column = std.floor(fall.x / lattice.x);
    const shifted = d.vec2f(fall.x, fall.y + std.fract(column * 0.618) * lattice.y * 3);
    const local = shifted - (std.floor(shifted / lattice) + 0.5) * lattice;
    const drop = capsule(
      d.vec3f(local, p.z),
      d.vec3f(0, 0.21, 0),
      d.vec3f(0, -0.15, 0),
      0.012,
      0.045 * rain,
    );
    // Nothing falls through the cloth
    const dry = std.abs(p.x - std.sin(pose.$.a.z) * -0.4) - wide * 0.98;
    const shelter = std.max(-dry, p.y - 0.42);
    const wet = std.max(drop, std.min(shelter * 0.8, 0.4));
    const kept = std.select(drop, wet, p.y < 0.42 && dry < 0);
    if (kept < near.x) near = d.vec2f(std.max(kept, std.length(p.xy) - 1.4), RAIN);
  }
  return near;
};

const ink = (p: d.v3f, _normal: d.v3f, part: number) => {
  'use gpu';
  if (part > 1.5) return 0.85;
  if (part > 0.5) return 0.92;
  const q = own(p);
  const turn = (std.atan2(q.z, q.x) / (Math.PI * 2)) * 8 + 0.5 + 8;
  const gore = std.floor(turn) % 2;
  const seam = std.smoothstep(0.42, 0.47, std.abs(std.fract(turn) - 0.5));
  return std.max(std.mix(0.24, 0.92, gore), seam * 0.9);
};

export const umbrella: Creature = { field, ink };
