// VOLCANO: a cone that grows out of the page, smokes, and throws letters about

import { opSmoothUnion } from '@typegpu/sdf';
import { d, std, tgpu } from 'typegpu';
import { pose, type Creature, type Pose } from './figures.ts';
import { turnX } from './shapes.ts';

const [ROCK, SMOKE, BOMB] = [0, 1, 2];
const PUFFS = 7;
const BOMBS = 7;
const CRATER = 0.02;

/** What a volcano is up to, as `field` reads it. */
export const volcanoPose = (held: {
  grown: number;
  /** How hard it erupts, and for how many seconds it has. */
  blow: number;
  since: number;
}): Pose => ({ a: [held.grown, held.blow, held.since, 0], b: [0, 0, 0, 0] });

const own = (p: d.v3f) => {
  'use gpu';
  return turnX(p - d.vec3f(0, -0.12, 0), -0.42);
};

/** The mountain's radius at a height, widening to its foot. */
const girth = (y: number) => {
  'use gpu';
  const down = std.max(CRATER - y, 0) / 0.72;
  return 0.2 + 0.3 * down + 0.5 * down * down;
};

const gully = (q: d.v3f) => {
  'use gpu';
  const angle = std.atan2(q.z, q.x);
  return std.sin(angle * 9 + std.sin(q.y * 9) * 0.7) * 0.6 + std.sin(angle * 23 + q.y * 5) * 0.4;
};

const field = (p: d.v3f) => {
  'use gpu';
  const grown = pose.$.a.x;
  const angry = pose.$.a.y;
  const time = pose.$.a.z;
  const q = own(p) + d.vec3f(0, (1 - grown) * 0.72, 0);
  const r = std.length(q.xz);
  let rock = (r - girth(q.y) - gully(q) * 0.018) * 0.62;
  rock = std.max(rock, q.y - CRATER - gully(q) * 0.012, -0.72 - q.y);
  // Hollow at the top
  rock = std.max(rock, -(std.length(q - d.vec3f(0, CRATER + 0.06, 0)) - 0.19));
  let near = d.vec2f(rock, ROCK);
  if (angry <= 0) return near;

  let smoke = d.f32(10);
  for (const i of tgpu.unroll(std.range(PUFFS))) {
    const age = std.fract(time * 0.42 + d.f32(i) / PUFFS);
    const drift = d.vec3f(
      std.sin(d.f32(i) * 2.4 + age * 3) * 0.2 * age + age * age * 0.5,
      CRATER + 0.03 + age * 1.05 - age * age * 0.2,
      std.cos(d.f32(i) * 1.7) * 0.1 * age,
    );
    const size = (0.1 + 0.25 * age) * std.smoothstep(1, 0.8, age) * angry;
    smoke = opSmoothUnion(smoke, std.length(q - drift) - size, 0.025);
  }
  if (smoke < near.x) near = d.vec2f(smoke, SMOKE);
  let bombs = d.f32(10);
  for (const i of tgpu.unroll(std.range(BOMBS))) {
    const age = std.fract(time * 0.5 + d.f32(i) * 0.381);
    const way = d.f32(i) * 2.4 + 0.5;
    const out = d.vec3f(std.cos(way) * 1.05 * age, 0, std.sin(way) * 0.5 * age);
    const high = CRATER + 0.1 + 2.35 * age - 2.9 * age * age;
    bombs = std.min(bombs, std.length(q - out - d.vec3f(0, high, 0)) - 0.09 * angry);
  }
  if (bombs < near.x) near = d.vec2f(bombs, BOMB);
  return near;
};

const ink = (p: d.v3f, normal: d.v3f, part: number) => {
  'use gpu';
  if (part > 1.5) return 1;
  // Smoke is drawn by its edges
  if (part > 0.5) return -0.1 + 0.45 * std.smoothstep(0.1, -0.7, normal.y);
  const grown = pose.$.a.x;
  const angry = pose.$.a.y;
  const since = pose.$.a.z;
  const q = own(p) + d.vec3f(0, (1 - grown) * 0.72, 0);
  const down = CRATER - q.y;
  const angle = std.atan2(q.x, q.z);
  // Lava runs down three gullies, and stays the colour of the paper
  let lava = d.f32(0);
  for (const i of tgpu.unroll(std.range(3))) {
    const way = (d.f32(i) - 1) * 0.95 + std.sin(q.y * 11 + d.f32(i) * 2) * 0.12;
    const wide = 0.13 + 0.06 * std.sin(q.y * 17 + pose.$.time * 3);
    const run = std.min(since * 0.45, 0.42 + 0.12 * d.f32(i)) * angry;
    lava = std.max(
      lava,
      std.smoothstep(wide, wide * 0.6, std.abs(angle - way)) *
        std.smoothstep(run, run - 0.05, down),
    );
  }
  const rock = 0.72 + 0.28 * std.smoothstep(-0.3, 0.3, gully(q) * -1);
  return std.mix(rock, 0, lava);
};

export const volcano: Creature = { field, ink };
