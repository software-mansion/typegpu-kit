// The colours of the washing, and the prints that need no stitches: in metres from the middle of a
// piece's top edge, a colour and how much the print thickens the cloth

import { perlin2d } from '@typegpu/noise';
import { d, std } from 'typegpu';
import { PIECE } from './pieces.ts';
import { hexToLinearRgb } from './colours.ts';

export const grain = (p: d.v2f) => {
  'use gpu';
  return perlin2d.sample(p) * 0.5 + perlin2d.sample(p * 2.3 + 7) * 0.3;
};

export const box = (p: d.v2f, half: d.v2f, round: number) => {
  'use gpu';
  const q = std.abs(p) - half + round;
  return std.length(std.max(q, d.vec2f())) + std.min(std.max(q.x, q.y), 0) - round;
};

export const cover = (distance: number) => {
  'use gpu';
  return std.saturate(0.5 - distance / 0.0022);
};

/** A knitted stitch, a V: its shade in x and its height in y. */
export const knit = (q: d.v2f) => {
  'use gpu';
  const x = std.abs(std.fract(q.x) - 0.5);
  const y = std.fract(q.y + x * 1.1);
  const leg = std.abs(x - 0.25) / 0.25;
  const round = std.saturate(1 - leg * leg);
  const lap = std.sin(y * Math.PI);
  return d.vec2f(0.62 + 0.38 * round * (0.55 + 0.45 * lap), round * (0.6 + 0.4 * lap));
};

const heart = (p: d.v2f) => {
  'use gpu';
  const q = d.vec2f(std.abs(p.x), p.y + 0.15);
  const body = std.length(q - d.vec2f(0.28, 0.42)) - 0.36;
  const tip = std.max(q.x * 0.72 + (-q.y - 0.42) * 0.69 + 0.04, q.y - 0.42);
  return std.min(body, tip);
};

const MINT = hexToLinearRgb('#a9dccb');
const YELLOW = hexToLinearRgb('#ffc22e');
export const CREAM = hexToLinearRgb('#fdf3df');
const BLUE = hexToLinearRgb('#17306b');
const RED = hexToLinearRgb('#d3261d');
export const WHITE = hexToLinearRgb('#fbf7ee');
export const STITCH = hexToLinearRgb('#cf2436');
export const LEAF = hexToLinearRgb('#2c62b8');
const SKY = hexToLinearRgb('#a9d3f0');
export const PINK = hexToLinearRgb('#f0386b');
export const ROSE = hexToLinearRgb('#ffd9cf');
export const GREEN = hexToLinearRgb('#0f6b5c');
export const LIME = hexToLinearRgb('#ffd45e');
const SEA = hexToLinearRgb('#1f7fc4');
export const CORAL = hexToLinearRgb('#ff6a4d');
const LILAC = hexToLinearRgb('#d6cdf7');
const PLUM = hexToLinearRgb('#8f7fe0');

export const jerseyDye = (u: number, v: number) => {
  'use gpu';
  let dye = d.vec3f(YELLOW);
  const x = std.abs(u);
  const along = (x - 0.46) * 0.814 - (v + 0.26) * 0.581;
  const cuffs = cover(std.abs(along - 0.135) - 0.018);
  dye = std.mix(dye, BLUE, cuffs * std.step(0.34, x));
  dye = std.mix(dye, RED, cover(std.abs(along - 0.09) - 0.011) * std.step(0.34, x));
  dye = std.mix(dye, BLUE, cover(std.abs(v + 1.07) - 0.014));
  const collar = std.sqrt(u * u + v * v * 0.75) - 0.158;
  dye = std.mix(dye, BLUE, cover(collar));
  return d.vec4f(dye, 0.2);
};

export const boxersDye = (uv: d.v2f) => {
  'use gpu';
  const grid = uv / 0.105 + d.vec2f(0.5, 0.2);
  const row = std.floor(grid.y);
  const cell = d.vec2f(std.fract(grid.x + std.fract(row * 0.5)) - 0.5, std.fract(grid.y) - 0.5);
  let dye = d.vec3f(SKY);
  const clear = std.smoothstep(0.02, 0.05, box(uv + d.vec2f(0, 0.245), d.vec2f(0.29, 0.09), 0.03));
  dye = std.mix(dye, RED, std.saturate(0.5 - heart(cell * 2.7) * 14) * clear);
  dye = std.mix(dye, WHITE, cover(box(uv + d.vec2f(0, 0.245), d.vec2f(0.31, 0.1), 0.03)));
  const band = cover(-uv.y - 0.075);
  const ribs = 0.86 + 0.14 * std.sin(uv.x * 420);
  dye = std.mix(dye, RED * ribs, band);
  return d.vec4f(dye, band * 0.6);
};

export const towelDye = (uv: d.v2f) => {
  'use gpu';
  const loops = 0.88 + grain(uv * 130) * 0.2;
  const v = -uv.y;
  let dye = std.select(WHITE, SEA, std.fract(uv.x / 0.172 + 0.25) < 0.5);
  const block = box(uv + d.vec2f(0, 0.47), d.vec2f(0.4, 0.23), 0.02);
  dye = std.mix(dye, CORAL, cover(block));
  const bands = std.min(std.abs(v - 0.12), std.abs(v - 1.18)) - 0.02;
  dye = std.mix(dye, CORAL, cover(bands));
  return d.vec4f(dye * loops, 0.45 + grain(uv * 130) * 0.4);
};

export const pillowDye = (uv: d.v2f) => {
  'use gpu';
  let dye = std.mix(LILAC, PLUM, 0.12 + 0.1 * std.sin(uv.y * 160));
  const edge = -std.max(std.abs(uv.x) - 0.52, std.abs(uv.y + 0.36) - 0.36);
  dye = std.mix(dye, PLUM, cover(std.abs(edge - 0.05) - 0.006));
  // Stars, scattered on a grid
  const grid = uv / 0.13;
  const cell = std.floor(grid);
  const pick = perlin2d.sample(cell * 0.77 + 0.31);
  const q = std.abs(std.fract(grid) - 0.5);
  const star = std.sqrt(q.x) + std.sqrt(q.y) - 0.42;
  const clear = std.step(0.05, box(uv + d.vec2f(0, 0.34), d.vec2f(0.4, 0.17), 0.02));
  dye = std.mix(dye, WHITE, std.saturate(0.5 - star * 14) * std.step(0.05, pick) * clear);
  return d.vec4f(dye, 0.1);
};

export const linenDye = (uv: d.v2f, piece: number) => {
  'use gpu';
  const stripe = std.step(0.5, std.fract(uv.x / 0.24));
  const check = std.step(0.5, std.fract(uv.x / 0.2)) + std.step(0.5, std.fract(uv.y / 0.2));
  if (piece === PIECE.blanket) {
    return d.vec4f(std.mix(WHITE, RED, check * 0.42), 0.1);
  }
  if (piece === PIECE.curtain) {
    return d.vec4f(MINT * 1, 0.1);
  }
  if (piece === PIECE.cloth) {
    return d.vec4f(std.mix(WHITE, SEA, stripe), 0.1);
  }
  return d.vec4f(ROSE * 1, 0.1);
};
