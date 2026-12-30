// The cast: whose head sits on which shoulders, and what the atlas holds

import { d, std } from 'typegpu';
import type { Box } from './atlas.ts';
import { cat, cyclops, faun, gorgon } from './beasts.ts';
import { egg, limb, lock, press, type Sculpt } from './clay.ts';
import type { Member } from './member.ts';
import { cherub, muse, sage, warrior } from './people.ts';

export const HEAD_BOX: Box = { low: d.vec3f(0, -1.3, -1.1), high: d.vec3f(1.2, 1.45, 1.1) };
export const BODY_BOX: Box = { low: d.vec3f(0, -2.5, -0.95), high: d.vec3f(1.5, -0.3, 0.75) };

export const CAST: readonly Member[] = [cherub, warrior, muse, faun, cat, sage, gorgon, cyclops];

/** A neck on a chest, its shoulders sloping down from it. */
const chest = (p: d.v3f) => {
  'use gpu';
  let s = limb(p, d.vec3f(0, -0.5, -0.2), d.vec3f(0, -1.3, -0.3), 0.38, 0.45);
  s = press(s, limb(p, d.vec3f(0.4, -0.55, -0.24), d.vec3f(0.07, -1.24, 0.14), 0.05, 0.07), 0.08);
  s = press(s, limb(p, d.vec3f(0.1, -1.1, -0.4), d.vec3f(1, -1.6, -0.35), 0.3, 0.32), 0.2);
  let trunk = limb(p, d.vec3f(0, -1.78, -0.2), d.vec3f(0.95, -1.6, -0.3), 0.5, 0.36);
  trunk = press(trunk, egg(p, d.vec3f(0.3, -1.75, 0.05), d.vec3f(0.42, 0.34, 0.32)), 0.15);
  return press(s, trunk, 0.16);
};

/** A mantle in folds that hang from the shoulders. */
const mantled: Sculpt = (p) => {
  'use gpu';
  const s = chest(p);
  const fall = std.length(d.vec2f(p.x * 0.8, p.y + 0.75));
  const folds = lock(fall * 5.2 + p.x * 0.5);
  const open = std.length(d.vec2f(p.x * 0.95, p.y + 0.95)) - 0.56;
  return press(s, std.max(s - 0.03 - 0.06 * folds, -open) * 0.8, 0.03);
};

/** A ruff of fur in rows of locks. */
const furred: Sculpt = (p) => {
  'use gpu';
  const s = press(chest(p), limb(p, d.vec3f(0, -0.9, -0.05), d.vec3f(0, -1.7, 0.1), 0.5, 0.5), 0.2);
  const row = -p.y * 3.4 + p.x * 0.5;
  const level = std.floor(row);
  const down = row - level;
  const across = std.atan2(p.x, p.z + 0.5) * 3 + level * 0.5;
  // Each lock narrows to a tip that stands off the row under it
  const aside = (std.fract(across) - 0.5) / (0.55 * std.sqrt(1.02 - down));
  const tuft = std.sqrt(std.saturate(1 - aside * aside)) * (0.3 + 0.7 * down);
  const grain = 0.2 * lock(aside * 1.5 + 0.5);
  return (s - 0.01 - 0.085 * tuft * (1 - grain)) * 0.8;
};

/** A cuirass, its neckline and straps raised. */
const armoured: Sculpt = (p) => {
  'use gpu';
  const s = chest(p);
  const neckline = std.length(d.vec2f(p.x * 0.9, p.y + 0.95)) - 0.58;
  const strap = std.abs(p.x - 0.55 + (p.y + 1.6) * 0.15) - 0.13;
  let plate = std.max(s - 0.05, -neckline);
  plate = std.min(plate, std.max(s - 0.085, std.abs(neckline - 0.05) - 0.045));
  plate = std.min(plate, std.max(std.max(s - 0.1, strap), -neckline));
  return press(s, plate * 0.9, 0.015);
};

/** The shoulders a member has, by their place after the heads in the atlas. */
export const BODIES = { mantle: 0, fur: 1, armour: 2 };

/** Every model in the atlas: the cast's heads, then the shoulders. */
export const MODELS = [
  ...CAST.map(({ sculpt }) => ({ sculpt, box: HEAD_BOX })),
  ...[mantled, furred, armoured].map((sculpt) => ({ sculpt, box: BODY_BOX })),
];
