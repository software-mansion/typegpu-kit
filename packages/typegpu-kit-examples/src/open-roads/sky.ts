// The air around the land: pale horizon, blue zenith, drifting clouds and night stars

import { perlin2d, randf } from '@typegpu/noise';
import { d, std } from 'typegpu';
import { dusk, shade, time } from './palette.ts';

export const AIR = d.vec3f(0.72, 0.84, 0.93);
export const NIGHT_AIR = d.vec3f(0.018, 0.034, 0.075);

export const sky = (look: d.v3f) => {
  'use gpu';
  const up = look.y;
  const horizon = std.mix(AIR, NIGHT_AIR, dusk.$);
  if (up <= 0) {
    const below = std.mix(d.vec3f(0.42, 0.62, 0.82), d.vec3f(0.008, 0.016, 0.04), dusk.$);
    return std.mix(horizon, below, std.smoothstep(0, -0.55, up)) * shade.$;
  }
  const zenith = std.mix(d.vec3f(0.12, 0.36, 0.78), d.vec3f(0.004, 0.008, 0.026), dusk.$);
  let stars = d.f32(0);
  if (dusk.$ > 0) {
    const g = look * 70;
    randf.seed3(std.floor(g));
    const s = randf.sample();
    const mid = d.vec3f(randf.sample(), randf.sample(), randf.sample()) * 0.6 + 0.2;
    const diff = std.fract(g) - mid;
    stars =
      std.select(d.f32(0), 0.3 + s / 0.06, s < 0.06) *
      std.smoothstep(0.017, 0.001, std.dot(diff, diff));
  }
  const clear = std.mix(horizon, zenith, std.pow(up, 0.62)) + stars * dusk.$ * 0.6;
  const at = (look.xz / (up + 0.12)) * 0.9 + d.vec2f(0.011, 0.006) * time.$;
  const billows =
    perlin2d.sample(at) + perlin2d.sample(at * 2.3 + 9.1) * 0.5 + perlin2d.sample(at * 5.1) * 0.22;
  const cover = std.smoothstep(0.1, 0.34, billows) * std.smoothstep(0.02, 0.16, up);
  return std.mix(clear, d.vec3f(0.98, 0.97, 0.95) * (1 - dusk.$ * 0.97), cover * 0.75) * shade.$;
};
