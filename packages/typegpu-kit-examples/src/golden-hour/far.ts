import { skies } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std } from 'typegpu';
import type { Air } from './air.ts';
import { GROUND, miePhase } from './medium.ts';

/** Sky radiance, exposed, that drowns the stars. */
const DAZZLE = 0.06;
/** Height of the thin clouds, in kilometres. */
const CIRRUS = 4.2;
const starAt = skies.stars({ cells: 70, chance: 0.22, size: 1.1 });

const ridge = (x: number, seed: number) => {
  'use gpu';
  return (
    0.5 +
    0.5 * perlin2d.sample(d.vec2f(x, seed)) +
    0.24 * perlin2d.sample(d.vec2f(x * 2.3, seed + 5)) +
    0.12 * perlin2d.sample(d.vec2f(x * 5.1, seed + 9)) +
    0.05 * perlin2d.sample(d.vec2f(x * 13, seed + 13))
  );
};

/** Slopes to the tops of two ranges of mountains, low by `gap` where the sun goes down. */
const backAt = (turn: number, gap: number) => {
  'use gpu';
  return 0.016 + 0.05 * std.max(ridge(turn * 2.6, 3.1), 0) * gap;
};
const frontAt = (turn: number, gap: number) => {
  'use gpu';
  return 0.002 + 0.034 * std.max(ridge(turn * 4.6, 17.7), 0) * gap;
};

/** What lies behind the sitter: the computed sky, its stars and high clouds, and two far ranges. */
export function createFar(air: Air) {
  const cirrus = (direction: d.v3f, sky: d.v3f) => {
    'use gpu';
    const out = direction.y;
    if (out < 0.012) {
      return d.vec3f(sky);
    }
    const t = CIRRUS / (out + 0.02);
    const p = d.vec2f(direction.x, direction.z) * (t * 2.3);
    const warp = perlin2d.sample(p * 0.021 + 3.7);
    const streak =
      perlin2d.sample(d.vec2f(p.x * 0.028 + warp * 0.9, p.y * 0.05 + 1.3)) +
      0.5 *
        perlin2d.sample(d.vec2f(p.x * 0.09 + p.y * 0.05, p.y * 0.17 - p.x * 0.03) + warp * 1.6) +
      0.26 * perlin2d.sample(d.vec2f(p.x * 0.2 + p.y * 0.16, p.y * 0.42) + warp * 2);
    const cover = std.smoothstep(-0.02, 0.75, streak) * std.smoothstep(0.012, 0.09, out) * 0.62;
    const sun = air.sun();
    const cosine = std.dot(direction, sun);
    // The sun sets later up there, and its last light comes from below
    const high = sun.y + (t * cosine) / GROUND;
    const lit =
      air.sunAt(CIRRUS, high) * (0.06 + 0.3 * miePhase(cosine)) + air.manyAt(CIRRUS, high) * 1.1;
    return std.mix(sky, sky * 0.55 + lit, cover);
  };

  return {
    /** The stars, which take derivatives and so come before any branch. */
    stars: (direction: d.v3f) => {
      'use gpu';
      const star = starAt(direction);
      const tint = std.mix(d.vec3f(1, 0.8, 0.6), d.vec3f(0.72, 0.84, 1), star.seed.y);
      return tint * (star.disc * (0.1 + 2.4 * std.pow(star.seed.x, 5)));
    },
    /** The light from a direction above the ground, not yet exposed, with edges `soft` radians wide. */
    seen: (direction: d.v3f, soft: number, stars: d.v3f) => {
      'use gpu';
      const light = air.light();
      const sky = air.sky(direction);
      let color = cirrus(direction, sky);
      const dark = std.saturate(
        1 - std.dot(color, d.vec3f(0.3, 0.6, 0.1)) * (light.exposure / DAZZLE),
      );
      color += (stars * (dark * dark)) / light.exposure;
      color += air.disc(direction);
      const turn = std.atan2(direction.x, -direction.z);
      const rise = direction.y / std.max(std.length(direction.xz), 1e-4);
      if (rise > 0.12) {
        return color;
      }
      const near = std.saturate(
        std.dot(std.normalize(direction.xz + 1e-5), std.normalize(air.sun().xz + 1e-5)),
      );
      const gap = 1 - 0.75 * std.smoothstep(0.94, 1, near);
      const land = std.mix(light.up, light.far, 0.5) * d.vec3f(0.24, 0.2, 0.2);
      const flat = std.normalize(d.vec3f(direction.x, std.max(rise, 0.002), direction.z));
      color = std.mix(
        color,
        air.through(land, flat, d.f32(95)),
        std.saturate((backAt(turn, gap) - rise) / soft + 0.5),
      );
      color = std.mix(
        color,
        air.through(land, flat, d.f32(42)),
        std.saturate((frontAt(turn, gap) - rise) / soft + 0.5),
      );
      return color;
    },
  };
}
