// The grid of cells the water lives on, its clock, and the weather over it

import { randf } from '@typegpu/noise';
import { d, std } from 'typegpu';
import { CELL, CELLS, PAGE } from './week.ts';

/** One tick of the week in seconds. */
export const TICK = 1 / 60;
/** The cells of a tile that one raindrop at a time falls in, and how far a drop spreads. */
const DROP = { tile: 14, spread: 2.8, ticks: 4, share: 0.24 };
/** Makes a drop hold the water that falls on its whole tile. */
const DROP_PEAK = DROP.tile ** 2 / (Math.PI * DROP.spread ** 2);

/** What falls on the page and what the hand does to it, written once a frame. */
export const Weather = d.struct({
  /** Middle of the shower, and its radius. */
  at: d.vec2f,
  radius: d.f32,
  /** Water the shower brings, in cubic day columns a second. */
  rain: d.f32,
  /** Where the finger is in the water, and how it moves. */
  finger: d.vec2f,
  push: d.vec2f,
  /** Water the finger pours, in cubic day columns a second. */
  pour: d.f32,
  /** How far the front lip has sunk, from 0 to 1. */
  open: d.f32,
  /** How hard the wind blows what floats over the front, but for the sync and the stand-up. */
  gale: d.f32,
  /** Height a second that dries off everywhere. */
  drying: d.f32,
  /** How far the water comes to rest, from 0 in a storm to 1. */
  still: d.f32,
  seconds: d.f32,
});

export const inPage = (cell: d.v2i) => {
  'use gpu';
  return cell.x >= 0 && cell.y >= 0 && cell.x < CELLS.x && cell.y < CELLS.z;
};

export const indexOf = (cell: d.v2i) => {
  'use gpu';
  return d.u32(cell.x + cell.y * CELLS.x);
};

/** The middle of a cell on the page. */
export const placeOf = (cell: d.v2i) => {
  'use gpu';
  return (d.vec2f(cell) + 0.5) * CELL - d.vec2f(PAGE.width / 2, PAGE.depth / 2);
};

export const uvOf = (at: d.v2f) => {
  'use gpu';
  return at / d.vec2f(PAGE.width, PAGE.depth) + 0.5;
};

/** The share of a raindrop that falls on a cell this tick, 1 on average under full rain. */
export const dropAt = (cell: d.v2i, seconds: number) => {
  'use gpu';
  const beat = std.floor(seconds / (TICK * DROP.ticks)) % 4096;
  // The tiles lie elsewhere at every beat, so that no lattice shows in the drops
  randf.seed2(d.vec2f(beat * 0.37, 5.1));
  const from = d.vec2f(cell) + std.floor(d.vec2f(randf.sample(), randf.sample()) * DROP.tile);
  const tile = std.floor(from / DROP.tile);
  randf.seed3(d.vec3f(tile, beat) * 0.173 + 0.31);
  const middle = d.vec2f(randf.sample(), randf.sample()) * (DROP.tile - 6) + 3;
  const away = (from - tile * DROP.tile - middle) / DROP.spread;
  return std.mix(1, std.exp(-std.dot(away, away)) * DROP_PEAK, DROP.share);
};
