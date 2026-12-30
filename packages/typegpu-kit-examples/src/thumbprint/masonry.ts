// The dam's built face, block on block between the hills it joins, and the crack that runs up it

import { randf } from '@typegpu/noise';
import { d, std } from 'typegpu';
import { CORE, floorAt, PERIOD } from './grid.ts';
import { BLOCKS, builtAt, DAM } from './water.ts';

export const STONE = d.vec3f(0.42, 0.39, 0.35);

const hash = (x: number) => {
  'use gpu';
  randf.seed2(d.vec2f(x, 7.7));
  return randf.sample();
};

/** How dark a crack is at `x` along the wall on course `row`, as it opens from the water up. */
const crackAt = (x: number, row: number, opened: number, seed: number) => {
  'use gpu';
  const course = std.floor(row);
  const jog = std.mix(hash(course + seed), hash(course + 1 + seed), std.fract(row));
  const wide = (0.003 + opened * 0.011) * (0.5 + hash(course * 3 + seed));
  const reach = std.smoothstep(0, 2, opened * 17 - row);
  return std.smoothstep(wide, wide * 0.4, std.abs(x - (jog - 0.5) * 0.22)) * reach;
};

/** The colour of the land with the dam on it, `cracked` up to 1. */
export const masonry = (
  q: d.v2f,
  height: number,
  normal: d.v3f,
  wide: number,
  cracked: number,
  albedo: d.v3f,
) => {
  'use gpu';
  const to = q - CORE;
  const radius = std.length(to) / PERIOD;
  const turn = std.atan2(to.y, to.x + 1e-4) - DAM.angle;
  const row = (height - floorAt(q)) * BLOCKS.rows;
  // Where the wall is torn open, its blocks run into it
  const beside = std.abs(to.x * normal.z - to.y * normal.x) / (radius * PERIOD);
  const inward = beside > 0.6 * std.length(normal.xz) && beside > 0.3;
  const along = std.select(turn * radius, radius, inward) * BLOCKS.along + std.floor(row) * 0.5;
  const joint = std.max(
    std.abs(std.fract(row) - 0.5) * 2 - 0.12,
    std.abs(std.fract(along) - 0.5) * 2,
  );
  const tone = hash(std.floor(row) + std.floor(along) * 6.1);
  // From far up the blocks run together
  const near = std.smoothstep(0.02, 0.006, wide);
  const block = (0.72 + tone * 0.5) * (1 - 0.55 * std.smoothstep(0.78, 0.9, joint));
  const x = turn * radius;
  const crack = std.max(
    crackAt(x, row * 1.6, cracked * 1.6, d.f32(0)),
    crackAt(x - 0.09, row * 1.3, std.max(0, cracked * 1.4 - 0.5), d.f32(7)),
  );
  // Water seeps out of it and darkens the stone around
  const damp = std.exp(-std.abs(x) * 9) * cracked * 0.35;
  const stone =
    std.mix(0.85, block, near) * (1 - crack * 0.93 * std.select(d.f32(1), 0, inward)) * (1 - damp);
  return std.mix(albedo, STONE * stone, builtAt(q));
};
