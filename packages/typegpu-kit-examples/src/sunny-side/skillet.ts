import { perlin3d } from '@typegpu/noise';
import { cameras } from '@typegpu/kit';
import { d, std, type TgpuUniform } from 'typegpu';
import { type Iron, RAW, SHELL, STEEL } from './iron.ts';
import { fresnel, glint, GRADUATED, type Light, NIGHT, SUNLIGHT } from './light.ts';
import { pitched, type Shot } from './shot.ts';
import type { White } from './white.ts';

/** How everything around the egg looks: its oil, the iron, the spatula's steel and the shells. */
export function createSkillet(parts: {
  shot: TgpuUniform<typeof Shot>;
  light: Light;
  white: White;
  iron: Iron;
}) {
  const { shot, light, white, iron } = parts;
  const { sunAt, inEgg, home, embers, yolkIn, ambientAt, skyIn } = light;

  const ironNormal = (point: d.v3f) => {
    'use gpu';
    const e = d.vec2f(1, -1) * 0.0015;
    return std.normalize(
      e.xyy * iron.field(point + e.xyy) +
        e.yyx * iron.field(point + e.yyx) +
        e.yxy * iron.field(point + e.yxy) +
        e.xxx * iron.field(point + e.xxx),
    );
  };

  const shadeOil = (point: d.v3f, eye: d.v3f) => {
    'use gpu';
    const time = shot.$.time;
    const wave = d.vec3f(point.xz * 21, time * 0.6);
    const fine = d.vec3f(point.xz * 64, time * 1.1);
    const slope =
      d.vec2f(perlin3d.sample(wave), perlin3d.sample(wave + 17)) * 0.05 +
      d.vec2f(perlin3d.sample(fine), perlin3d.sample(fine + 9)) * 0.045;
    const normal = std.normalize(d.vec3f(slope.x, 1, slope.y));
    const toSun = std.normalize(d.vec3f(0, shot.$.lamp, 0) - point);
    const sun = sunAt(point) * (home() * white.clears(point + d.vec3f(0, 0.012, 0)));
    const bounce = std.reflect(eye, normal);
    const shine = fresnel(-std.dot(eye, normal), 0.045);
    let color = d.vec3f(0.012, 0.0115, 0.012) * (sun * 0.3 + ambientAt(point, normal, toSun));
    color +=
      skyIn(d.vec3f(bounce.x, std.abs(bounce.y), bounce.z), d.f32(0)) * SUNLIGHT * shine * 0.75;
    color += sun * glint(normal, std.normalize(toSun - eye), d.f32(240)) * shine * 2.2;
    // The yolk in the oil, as a low sun in the sea
    color +=
      yolkIn(point, bounce, d.f32(0)) * (1.6 * shine * home()) + embers(point, bounce) * 0.016;
    return color;
  };

  const shadeIron = (point: d.v3f, eye: d.v3f) => {
    'use gpu';
    const normal = ironNormal(point);
    const kind = iron.kindAt(point);
    const toSun = std.normalize(d.vec3f(0, shot.$.lamp, 0) - point);
    const sun = sunAt(point) * home();
    const facing = -std.dot(eye, normal);
    const bounce = std.reflect(eye, normal);
    const mirror = skyIn(bounce, shot.$.tilt * 0.6) * SUNLIGHT + NIGHT * 4;
    const ambient = ambientAt(point, normal, toSun);
    const lit = std.saturate(std.dot(normal, toSun));
    const half = std.normalize(toSun - eye);
    if (kind === STEEL) {
      const held = inEgg(point);
      // Brushed along its length, and so far off that the air lies over it
      const brushed = perlin3d.sample(d.vec3f(point.x * 70, point.yz * 1.2)) * 0.13;
      // Pressed a little hollow, so that the whole sky slides across it
      const on = pitched(point - shot.$.spatula.xyz, shot.$.spatula.w) / shot.$.blade;
      const n = std.normalize(normal + d.vec3f(brushed + on.x * 0.22, brushed * 0.4, on.z * 0.3));
      const rim = 1 - std.smoothstep(0.25, 0.75, std.abs(pitched(normal, shot.$.spatula.w).y));
      const back = std.reflect(eye, n);
      const open = std.mix(0.22, 1, std.smoothstep(-0.25, 0.35, back.y));
      const above =
        skyIn(d.vec3f(back.x, std.abs(back.y) * 0.8 + 0.12, back.z), d.f32(0)) * (SUNLIGHT * open);
      const steel =
        std.mix(above, d.vec3f(std.dot(above, d.vec3f(0.3, 0.55, 0.15))), 0.7) *
          (0.8 + brushed * 1.6) *
          (0.45 + 0.55 * std.saturate(n.y + 0.4)) +
        sun * d.vec3f(0.5, 0.49, 0.47) * (glint(n, half, d.f32(22)) * 0.6 + lit * 0.05) +
        yolkIn(held, pitched(back, shot.$.carried.w), d.f32(1.6)) * 0.3 +
        above * (rim * 1.5) +
        NIGHT * (1.6 + brushed * 5);
      const veil =
        1 - std.exp(std.max(std.distance(point, cameras.current.$.position) - 2.6, 0) * -0.13);
      return std.mix(steel, skyIn(eye, shot.$.tilt) * (SUNLIGHT * GRADUATED), veil);
    }
    if (kind === SHELL) {
      const speck = perlin3d.sample(point * 60) * 0.06;
      // The yolk shines through its shell, as a lamp through paper
      const inner = std.exp(
        std.distance(point, d.vec3f(0, std.min(shot.$.drop.x, shot.$.shells.y), 0)) * -4,
      );
      const lantern = d.vec3f(1, 0.4, 0.13) * (inner * 0.05 * (0.4 + 0.6 * std.saturate(facing)));
      return (
        d.vec3f(0.86, 0.6, 0.42) * (1 + speck) * (sun * lit * 0.3 + ambient * 1.6) +
        lantern * (1 + speck * 2)
      );
    }
    if (kind === RAW) {
      const wet = glint(normal, std.normalize(d.vec3f(-0.5, 0.75, 0.3) - eye), d.f32(60));
      return (
        d.vec3f(0.075, 0.024, 0.0012) * std.saturate(facing) +
        mirror * fresnel(facing, 0.05) +
        wet * 0.02
      );
    }
    const grain = perlin3d.sample(point * 90) * 0.5 + 0.5;
    return (
      d.vec3f(0.022, 0.021, 0.022) * (0.7 + grain * 0.6) * (sun * lit + ambient * 1.4) +
      mirror * fresnel(facing, 0.04) * 0.32 +
      yolkIn(point, bounce, d.f32(0.9)) * (0.1 * home()) +
      embers(point, normal) * 0.007 +
      sun * glint(normal, half, d.f32(26)) * fresnel(facing, 0.04) * 0.9
    );
  };

  return { shadeOil, shadeIron };
}
