// Everything beyond the near hill: sky, sun, high cloud, ranges of peaks, and the lake under them

import { perlin2d } from '@typegpu/noise';
import { d, std, tgpu } from 'typegpu';
import { SIGN } from './flock.ts';
import { AIRGLOW, fbm, type Inside } from './inside.ts';

/** The lake lies this many metres under the eye. */
const DROP = 55;
/** The sun drawn larger than it is, as a long lens would: its radius, and its light per solid angle. */
const SUN_RADIUS = 0.058;
const SUN_LIGHT = 4.5;
/** How high each range stands over the lake, as a tangent, farthest first. */
const PEAKS = tgpu.const(d.arrayOf(d.f32, 4), [0.27, 0.15, 0.075, 0.035]);

const SKY_SIGN = d.vec2f(...SIGN);

export function createHorizon({ atmosphere, world, skyLight }: Inside) {
  /** Four ranges of hills behind the lake, 1.4 to 38 km away, over what is behind them. */
  const ranges = (behind: d.v3f, look: d.v3f, azimuth: number, sun: d.v3f) => {
    'use gpu';
    let color = d.vec3f(behind);
    const tangent = look.y / std.max(std.length(look.xz), 1e-3);
    if (tangent > 0.36) return color;
    const edge = 0.0016;
    for (let i = d.u32(0); i < 4; i++) {
      const k = d.f32(i);
      const at = azimuth * (1.6 + 1.5 * k) + k * 13.7 + 2.3;
      // The west stays open for the sunset
      const open = std.smoothstep(-1.25, 0.5, azimuth + k * 0.12);
      const tall = std.mix(0.03, PEAKS.$[i], open);
      const crag = 1 - 2 * std.abs(perlin2d.sample(d.vec2f(at * 1.7, k * 3.1 + 0.5)));
      const height = tall * (0.5 + 0.35 * crag + 0.55 * fbm(d.vec2f(at, k * 5.3)));
      const cover = std.smoothstep(-edge, edge, height - tangent);
      if (cover > 0) {
        const distance = 38000 * std.pow(0.33, k);
        const relief = d.vec2f(at * 11 + tangent * 22, tangent * (26 + 26 * k) - at * 5);
        const facing = fbm(relief);
        const level = d.vec3f(look.x, 0, look.z);
        const side = d.vec3f(-look.z, 0, look.x);
        const normal = std.normalize(-level * 0.55 + side * (facing * 1.7) + d.vec3f(0, 0.75, 0));
        const albedo = std.mix(
          d.vec3f(0.05, 0.075, 0.03),
          d.vec3f(0.11, 0.095, 0.06),
          std.saturate(facing + 0.5),
        );
        // Peaks keep the sun after the lake has lost it
        const up = atmosphere.sunTransmittanceAt(
          200 + std.saturate(tangent / 0.3) * std.min(distance * 0.1, 3300),
        );
        const snow =
          std.smoothstep(0.075, 0.13, tangent + facing * 0.035) * std.smoothstep(1.5, 0.5, k);
        const face = std.mix(albedo, d.vec3f(0.8, 0.82, 0.88), snow);
        const lit =
          face *
          (up * std.max(std.dot(normal, sun) * 0.8 + 0.2, 0) * 0.32 + skyLight(normal) * 0.9);
        color = std.mix(
          color,
          atmosphere.aerialPerspective(lit, std.normalize(level), distance),
          cover,
        );
      }
    }
    return color;
  };

  /** What lies beyond the hill: sky, sun, stars, ranges, and the lake that mirrors them. */
  const beyond = (ray: d.v3f, azimuth: number, sun: d.v3f, light: d.v3f, stars: d.v3f) => {
    'use gpu';
    let look = d.vec3f(ray);
    const lake = ray.y < 0;
    let distance = d.f32(0);
    if (lake) {
      distance = DROP / std.max(-ray.y, 1e-3);
      const at = ray.xz * distance;
      const t = world.$.time;
      const calm = 0.05 / (1 + distance * 0.0012);
      const wave =
        d.vec2f(
          perlin2d.sample(at * d.vec2f(0.035, 0.1) + d.vec2f(t * 0.22, 0)) +
            perlin2d.sample(at * d.vec2f(0.09, 0.27) - t * 0.35) * 0.6,
          perlin2d.sample(at * d.vec2f(0.03, 0.12) + d.vec2f(9, t * 0.27)) +
            perlin2d.sample(at * d.vec2f(0.11, 0.24) + t * 0.31) * 0.6,
        ) * calm;
      look = std.normalize(
        d.vec3f(ray.x + wave.x * 0.6, -ray.y + std.abs(wave.y) * 1.6 + 0.004, ray.z),
      );
    }
    const turned = std.select(azimuth, std.atan2(look.x, -look.z), lake);
    const apart = std.acos(std.clamp(std.dot(look, sun), -1, 1));
    let color =
      atmosphere.skyRadiance(look) + AIRGLOW * (1 + 2 * std.exp(-std.max(look.y, 0) * 6)) + stars;
    // Thin high cloud, which the sun still reaches after it has set below
    const high = look.xz / (std.max(look.y, 0) + 0.09);
    const drift = d.vec2f(world.$.time * 0.012, 0);
    const streaks =
      fbm(high * d.vec2f(0.5, 0.8) + drift + 3) * 0.75 +
      fbm(high * d.vec2f(1.9, 3.1) - drift + 11) * 0.3;
    // The birds have a clear sky behind their word
    const word = std.abs(d.vec2f(turned, look.y / std.max(std.length(look.xz), 1e-3)) - SKY_SIGN);
    const clear =
      std.saturate(world.$.formed) *
      std.smoothstep(0.85, 0.5, word.x) *
      std.smoothstep(0.4, 0.18, word.y);
    const cloud =
      std.smoothstep(0.02, 0.85, streaks) *
      std.smoothstep(0.03, 0.2, look.y) *
      0.8 *
      (1 - 0.9 * clear);
    const lift =
      atmosphere.sunTransmittanceAt(9000) * (0.05 + 0.16 * std.exp(-apart * 2.2)) +
      skyLight(d.vec3f(0, 1, 0)) * 0.3;
    color = std.mix(color, lift, cloud);
    // Refraction flattens a sun near the horizon
    const low = std.smoothstep(0.12, 0, sun.y);
    const offset = d.vec2f(
      turned - std.atan2(sun.x, -sun.z),
      (look.y / std.length(look.xz) - sun.y / std.length(sun.xz)) * (1 + 0.22 * low),
    );
    const radius = std.length(offset) / SUN_RADIUS;
    const disc = std.smoothstep(1.02, 0.96, radius);
    const limb = 0.55 + 0.45 * std.sqrt(std.max(1 - radius * radius, 0));
    const deep = std.mix(
      d.vec3f(1),
      d.vec3f(1, 0.62, 0.4),
      low * std.saturate(0.5 - (offset.y / SUN_RADIUS) * 0.5),
    );
    color += light * deep * (disc * limb * SUN_LIGHT * (1 - 0.45 * low));
    // The sun's aureole in the haze, wider than the tables can hold
    color +=
      light * (0.5 * std.exp(-apart * 11) + 0.1 * std.exp(-apart * 3.5)) * (0.1 + 0.16 * low);
    color = ranges(color, look, turned, sun);
    if (lake) {
      const grazing = std.pow(1 - std.saturate(-ray.y * 1.0), 5);
      const water = skyLight(d.vec3f(0, 1, 0)) * d.vec3f(0.02, 0.055, 0.07);
      color = std.mix(water, color, 0.12 + 0.88 * grazing);
      color = atmosphere.aerialPerspective(color, ray, distance);
    }
    return color;
  };

  return beyond;
}
