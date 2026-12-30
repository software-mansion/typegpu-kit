import { perlin3d } from '@typegpu/noise';
import { d, std, tgpu, type TgpuUniform } from 'typegpu';
import { EMBER, fresnel, glint, type Light, SUNLIGHT } from './light.ts';
import type { Run } from './run.ts';
import { type Shot, sunSine, YOLK } from './shot.ts';
import type { White } from './white.ts';

/** Places around a point that a run of yolk may light it from. */
const LAMPS = 16;
const WHITE = d.vec3f(0.94, 0.925, 0.88);
const TOAST = d.vec3f(0.52, 0.225, 0.055);
const CHAR = d.vec3f(0.035, 0.018, 0.01);

/** How the egg looks, at points in its own frame. */
export function createEgg(parts: {
  shot: TgpuUniform<typeof Shot>;
  light: Light;
  white: White;
  run: Run;
}) {
  const { shot, light, white, run } = parts;
  const { sunAt, ambientAt, skyIn, yolkGlow, yolkSkin } = light;

  /** Yolk that ran out, `poured` deep and fresh, on something that faces `normal`. */
  const pourAt = (point: d.v3f, eye: d.v3f, normal: d.v3f, poured: d.v3f) => {
    'use gpu';
    // A skin forms where it slows, and folds as the rest runs on under it
    const drift = d.vec3f(point.x * 7, point.z * 3.5 - shot.$.time * 0.22, shot.$.time * 0.1);
    const fold = perlin3d.sample(drift + perlin3d.sample(drift * 1.7) * 0.8);
    // Its own surface, which swells to a round lip where it runs
    const e = 0.014;
    const right = run.at(point.xz + d.vec2f(e, 0)).x - run.at(point.xz - d.vec2f(e, 0)).x;
    const near = run.at(point.xz + d.vec2f(0, e)).x - run.at(point.xz - d.vec2f(0, e)).x;
    const calm = std.normalize(
      d.vec3f(fold * 0.2 - right * 26, 1, fold * 0.13 - near * 26) + normal * 0.35,
    );
    const hot = std.saturate(poured.x * 13) * poured.y * (0.62 + fold * 1.7);
    const front = poured.y * (1 - std.smoothstep(0.006, 0.03, poured.x)) * shot.$.wound;
    const core =
      std.mix(
        d.vec3f(0.1, 0.016, 0.0006),
        d.vec3f(0.34, 0.08, 0.0028),
        std.saturate(hot + front * 0.6),
      ) *
      (0.9 + fold * 0.9);
    const above = std.reflect(eye, calm);
    const lampside = std.normalize(d.vec3f(-0.4, 0.8, 0.3) - eye);
    const sky = ambientAt(point, calm, d.vec3f(0, 0, -1));
    return (
      core * (shot.$.heat * (0.5 + 0.5 * std.saturate(-std.dot(eye, calm)))) +
      sky * yolkSkin() * 0.5 +
      skyIn(d.vec3f(above.x, std.abs(above.y), above.z), d.f32(0)) *
        (SUNLIGHT * fresnel(-std.dot(eye, calm), 0.05)) +
      d.vec3f(1, 0.8, 0.5) * (glint(calm, lampside, d.f32(110)) * 0.2)
    );
  };

  const shadeWhite = (point: d.v3f, eye: d.v3f, map: d.v4f) => {
    'use gpu';
    const e = 0.0032;
    const right = white.at(point.xz + d.vec2f(e, 0)).x - white.at(point.xz - d.vec2f(e, 0)).x;
    const near = white.at(point.xz + d.vec2f(0, e)).x - white.at(point.xz - d.vec2f(0, e)).x;
    const normal = std.normalize(d.vec3f(-right, 2 * e, -near));
    const toSun = std.normalize(d.vec3f(0, shot.$.lamp, 0) - point);
    const shade = white.shadeAt(point.xz);
    const open = std.smoothstep(shade.x - shade.y, shade.x + shade.y, point.y);
    const stands = std.saturate((point.y - shade.z) * 14 + 0.62);
    const thin = 1 - std.smoothstep(0.02, 0.16, map.w);

    // Towards its edge the white lies so thin that the iron shows, greased and clear
    const patch = perlin3d.sample(d.vec3f(point.xz * 9, 1.5));
    const sheer =
      std.smoothstep(0.02, 0.1, map.w) *
      (1 - std.smoothstep(0.14, 0.34, map.w)) *
      std.smoothstep(-0.1, 0.45, patch);
    const brown = std.saturate(
      thin * shot.$.crisp * (1.25 + patch * 1.1) - 0.18 + std.saturate(shot.$.crisp - 1) * 0.8,
    );
    let skin = std.mix(WHITE, TOAST, std.saturate(brown * 1.35));
    skin = std.mix(skin, CHAR, std.saturate(brown * shot.$.crisp * 1.1 - 0.75));

    // Raw it is clear as water
    const raw = 1 - std.smoothstep(0.5, 1, shot.$.spread);
    skin *= (1 - sheer * 0.16) * (1 - raw * 0.75);

    // White that lies over the yolk is lit from under, not from the sky's side
    const r = std.length(point.xz);
    const crown = shot.$.yolk + YOLK.half * std.sqrt(std.max(0, 1 - (r / YOLK.radius) ** 2));
    const under =
      (1 - std.smoothstep(YOLK.radius * 0.99, YOLK.radius * 1.09, r)) *
      (1 - std.smoothstep(0.012, 0.045, point.y - crown));
    // The eye takes some of the red out of low light on something white,
    // and closes a little to the day that stands beside a low yolk
    const day = sunSine(shot.$.sun, point.y, r) - shot.$.sun;
    const dawn = 1 - std.smoothstep(0.05, 0.3, shot.$.sun);
    const direct = sunAt(point) / (1 + std.max(day, 0) * dawn * 30);
    const sun =
      std.mix(
        direct,
        d.vec3f(1.12, 0.95, 0.7) * std.dot(direct, d.vec3f(0.4, 0.5, 0.1)),
        0.5 + thin * 0.4,
      ) *
      ((1 - under * 0.94) * std.mix(0.06, 1, std.smoothstep(0, 0.6, r - YOLK.radius)));
    const wrap = std.saturate((std.dot(normal, toSun) + 0.38) / 1.38);
    // Light that comes on through a puff towards the eye: the silver lining
    const through = std.saturate(std.dot(eye, toSun)) ** 3 * stands * stands;
    const lit = sun * (open * (wrap * 0.7 + through * 1.3) + 0.03 * stands);
    // The yolk is a broad lamp, so what it can't reach at a glance still warms
    const broad = YOLK.radius / std.max(std.length(point), YOLK.radius);
    const fill =
      std.mix(yolkGlow(d.f32(1)), d.vec3f(yolkGlow(d.f32(1)).x * 0.5), 0.3) *
      (SUNLIGHT * 0.09 * broad * broad * broad * (0.35 + 0.65 * wrap));
    const sky = ambientAt(point, normal, toSun) * (0.35 + 0.95 * stands);
    let color =
      skin * (lit * 0.6 + sky * (1 - under * 0.75) + fill * (1 - under) * (1 + thin * 1.2));

    const half = std.normalize(toSun - eye);
    const wet = std.mix(0.9, 0.35, stands) * (1 - brown * 0.6) + sheer * 1.6 + raw;
    const bounce = std.reflect(eye, normal);
    const shine = fresnel(-std.dot(eye, normal), 0.03) * wet;
    color += sun * open * glint(normal, half, d.f32(90)) * shine * 1.4;
    color +=
      skyIn(d.vec3f(bounce.x, std.abs(bounce.y), bounce.z), d.f32(0)) * SUNLIGHT * shine * 0.8;

    // The yolk shows through what little covers it, and warms the white that climbs it
    const cloaked = std.exp(-map.z * 1.1);
    const beside = std.exp(-std.max(r - YOLK.radius, 0) * 13) * 0.16;
    const glow = yolkGlow(std.sqrt(std.saturate(1 - (r / YOLK.radius) ** 2))) * SUNLIGHT * 0.5;
    // A veil about to tear is all but clear
    color *= 1 - under * (1 - std.saturate(map.z * 1.6)) * 0.9;
    color += glow * std.mix(beside, cloaked * 0.55 + 0.05, under) * shot.$.whole;

    // Yolk that ran out: hot where it is deep and fresh, and it lights the white it runs past
    if (shot.$.heat > 0) {
      const poured = run.smoothAt(point.xz);
      let nearby = d.f32(0);
      for (const k of tgpu.unroll(std.range(LAMPS))) {
        // A sunflower's spiral, so that no direction repeats
        const turn = k * 2.39996;
        const ring = 0.15 * Math.sqrt((k + 0.5) / LAMPS);
        nearby += std.saturate(
          run.at(point.xz + d.vec2f(Math.cos(turn), Math.sin(turn)) * ring).x * 22,
        );
      }
      const lamp = EMBER * ((nearby / LAMPS) * 0.3 * shot.$.heat);
      color = std.mix(
        color + skin * lamp,
        pourAt(point, eye, normal, poured),
        std.smoothstep(0.001, 0.009, poured.x),
      );
    }
    return color;
  };

  const shadeYolk = (point: d.v3f, eye: d.v3f, normal: d.v3f) => {
    'use gpu';
    const ripple = perlin3d.sample(d.vec3f(point.xz * 4, shot.$.time * 0.35)) * 0.012;
    const n = std.normalize(normal + d.vec3f(ripple, 0, ripple));
    const facing = std.saturate(-std.dot(eye, n));
    const bounce = std.reflect(eye, n);
    // Chalk at hard, and blisters past it
    const matte = std.smoothstep(0.3, 0.46, shot.$.sun);
    const mirror = skyIn(d.vec3f(bounce.x, std.abs(bounce.y), bounce.z), d.f32(0)) * SUNLIGHT;
    const spots = perlin3d.sample(point * 26) + perlin3d.sample(point * 11);
    const scorch = 1 - shot.$.venus * std.smoothstep(-0.25, 0.4, spots) * 0.75;
    let color = yolkGlow(facing) * (SUNLIGHT * 0.5 * scorch * (1 + matte * 0.35));
    color += yolkSkin() * ambientAt(point, n, d.vec3f(0, 0, -1)) * 0.6;
    // A window's light on a taut membrane, whatever the hour
    const pane = std.normalize(d.vec3f(-0.5, 0.75, -0.42));
    const across = std.normalize(std.cross(d.vec3f(0, 1, 0), pane));
    const along = std.cross(pane, across);
    const at = d.vec2f(std.dot(bounce, across), std.dot(bounce, along));
    // A soft box, bent by the round of the yolk
    const bent = std.abs(at + d.vec2f(0, at.x * at.x * 0.9)) - d.vec2f(0.3, 0.075) + 0.06;
    const edge = std.length(std.max(bent, d.vec2f())) - 0.06;
    const window = (1 - std.smoothstep(-0.035, 0.02, edge)) * std.step(0, std.dot(bounce, pane));
    const dim = std.mix(0.5, 1, std.smoothstep(0.005, 0.06, shot.$.sun));
    const level = std.max(std.dot(color, d.vec3f(0.3, 0.6, 0.1)), 0.02);
    color += mirror * fresnel(facing, 0.05) * (0.8 - matte * 0.5);
    color += d.vec3f(1, 0.93, 0.82) * (window * level * (1.6 - matte * 1.15) * dim);
    return color;
  };

  return { shadeWhite, shadeYolk, pourAt };
}
