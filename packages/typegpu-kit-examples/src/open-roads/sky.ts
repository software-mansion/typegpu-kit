// The air around the land: a pale horizon that far land fades into, blue overhead, and clouds

import { perlin2d, randf } from '@typegpu/noise';
import { d, std } from 'typegpu';
import { dusk, shaded, time } from './palette.ts';

/** What far land fades into, linear. */
export const AIR = [0.72, 0.84, 0.93] as const;
const HORIZON = d.vec3f(...AIR);
const ZENITH = d.vec3f(0.12, 0.36, 0.78);
const BELOW = d.vec3f(0.42, 0.62, 0.82);
const CLOUD = d.vec3f(0.98, 0.97, 0.95);
/** Noise cells per unit of the plane the clouds lie on, and how fast they drift over it. */
const SCALE = 0.9;
const DRIFT = d.vec2f(0.011, 0.006);

/** The same at night. */
export const NIGHT_AIR = [0.018, 0.034, 0.075] as const;
const NIGHT_HORIZON = d.vec3f(...NIGHT_AIR);
const NIGHT_ZENITH = d.vec3f(0.004, 0.008, 0.026);
const NIGHT_BELOW = d.vec3f(0.008, 0.016, 0.04);
/** Stars' grid, in cells across the sky, and the share of it that has one. */
const STARS = { cells: 70, share: 0.06 };

const starsIn = (look: d.v3f) => {
  'use gpu';
  const at = look * STARS.cells;
  randf.seed3(std.floor(at));
  const twinkle = randf.sample();
  const middle = d.vec3f(randf.sample(), randf.sample(), randf.sample()) * 0.6 + 0.2;
  const away = std.distance(std.fract(at), middle);
  const there = std.select(d.f32(0), 1, twinkle < STARS.share);
  return there * std.smoothstep(0.13, 0.03, away) * (0.3 + twinkle / STARS.share);
};

/** The sky in a direction, for `environment.background`. */
export const sky = (look: d.v3f) => {
  'use gpu';
  const up = look.y;
  const horizon = std.mix(HORIZON, NIGHT_HORIZON, dusk.$);
  if (up <= 0) {
    const below = std.mix(BELOW, NIGHT_BELOW, dusk.$);
    return std.mix(horizon, below, std.smoothstep(0, -0.55, up)) * shaded();
  }

  const zenith = std.mix(ZENITH, NIGHT_ZENITH, dusk.$);
  const clear = std.mix(horizon, zenith, std.pow(up, 0.62)) + starsIn(look) * dusk.$ * 0.6;
  const at = (look.xz / (up + 0.12)) * SCALE + DRIFT * time.$;
  const billows =
    perlin2d.sample(at) + perlin2d.sample(at * 2.3 + 9.1) * 0.5 + perlin2d.sample(at * 5.1) * 0.22;
  const cover = std.smoothstep(0.1, 0.34, billows) * std.smoothstep(0.02, 0.16, up);
  return std.mix(clear, CLOUD * (1 - dusk.$ * 0.97), cover * 0.75) * shaded();
};
