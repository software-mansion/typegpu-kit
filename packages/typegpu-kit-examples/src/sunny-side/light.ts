import { d, std, type TgpuUniform } from 'typegpu';
import { ALTITUDE, type Atmosphere } from './atmosphere.ts';
import { EGG, pitched, type Shot, sunSine, YOLK } from './shot.ts';

/** Sunlight outside the air, in the units the exposure brings to the screen. */
export const SUNLIGHT = 14;
/** A photographer's graduated filter over the bright half of the picture. */
export const GRADUATED = 0.17;
/** Starlight, in the units of `SUNLIGHT`. */
export const NIGHT = d.vec3f(0.0008, 0.0013, 0.0027);
/** Light of the yolk that ran out. */
export const EMBER = d.vec3f(0.9, 0.24, 0.02);
/** The yolk: runny, set to chalk, and burnt. */
const SKIN = {
  runny: d.vec3f(1, 0.25, 0.008),
  hard: d.vec3f(1, 0.43, 0.06),
  burnt: d.vec3f(0.34, 0.1, 0.012),
};

/** A highlight `sharp` tight, brighter as it narrows. */
export const glint = (normal: d.v3f, half: d.v3f, sharp: number) => {
  'use gpu';
  const close = std.max(std.dot(normal, half), 0);
  return ((sharp + 8) / 25) * close ** sharp;
};

export const fresnel = (cos: number, least: number) => {
  'use gpu';
  return least + (1 - least) * (1 - std.saturate(cos)) ** 5;
};

/** The light that everything in the pan shares, at the hour that each place has. */
export function createLight(shot: TgpuUniform<typeof Shot>, air: Atmosphere) {
  /** Sunlight at a place in the pan before anything shades it. */
  const sunAt = (point: d.v3f) => {
    'use gpu';
    const mu = sunSine(shot.$.sun, point.y, std.length(point.xz));
    return air.sunlight(ALTITUDE, mu) * SUNLIGHT;
  };

  /** The yolk's colour, which pales as it sets. */
  const yolkSkin = () => {
    'use gpu';
    const set = std.mix(SKIN.runny, SKIN.hard, std.smoothstep(0.29, 0.46, shot.$.sun));
    return std.mix(set, SKIN.burnt, shot.$.venus);
  };

  /** The egg's own frame, which the spatula carries off. */
  const inEgg = (point: d.v3f) => {
    'use gpu';
    return pitched(point - EGG - shot.$.carried.xyz, shot.$.carried.w) + EGG;
  };

  /** How much of the egg's light the pan still gets. */
  const home = () => {
    'use gpu';
    return 1 - std.smoothstep(0.05, 0.9, std.length(shot.$.carried.xyz));
  };

  /** Light on the pan from yolk that ran out. */
  const embers = (point: d.v3f, normal: d.v3f) => {
    'use gpu';
    const from = d.vec3f(0, 0.12, 0.15) - point;
    const away = std.length(from);
    return (
      EMBER *
      ((shot.$.heat * home() * std.saturate((std.dot(normal, from) / away) * 0.7 + 0.3)) /
        (1 + away * away * 3))
    );
  };

  /** The yolk's own light where its surface faces the eye by `facing`. */
  const yolkGlow = (facing: number) => {
    'use gpu';
    const low = air.sunlight(ALTITUDE, sunSine(shot.$.sun, d.f32(0), 0.42));
    const limb = 0.22 + 0.78 * std.saturate(facing) ** 0.7;
    // Even before it rises its core is warm
    return (low * 0.2 + d.vec3f(0.034, 0.022, 0.015)) * yolkSkin() * limb;
  };

  /** The yolk as a glossy thing mirrors it. */
  const yolkIn = (point: d.v3f, bounce: d.v3f, soft: number) => {
    'use gpu';
    const middle = d.vec3f(0, shot.$.yolk + YOLK.half * 0.6, 0) - point;
    const beam = std.max(std.dot(middle, bounce), 0);
    const miss = std.distance(middle, bounce * beam) / YOLK.radius;
    return (
      yolkGlow(1 - miss) * (SUNLIGHT * shot.$.whole * (1 - std.smoothstep(0.5, 1.1 + soft, miss)))
    );
  };

  const ambientAt = (point: d.v3f, normal: d.v3f, toSun: d.v3f) => {
    'use gpu';
    const mu = sunSine(shot.$.sun, d.f32(0), std.max(std.length(point.xz), 0.36));
    const sky = air.skylight(mu, normal.y, std.dot(normal, toSun)) * SUNLIGHT;
    // The eye takes most of the blue out of shade on something white
    return std.mix(sky, d.vec3f(std.dot(sky, d.vec3f(0.25, 0.6, 0.15))), 0.55) + NIGHT * 2;
  };

  /** The sky in a world direction, turned up by `tilt`. */
  const skyIn = (direction: d.v3f, tilt: number) => {
    'use gpu';
    const c = std.cos(tilt);
    const s = std.sin(tilt);
    const ahead = -direction.z;
    return air.skyAt(
      d.vec3f(ahead * c - direction.y * s, ahead * s + direction.y * c, direction.x),
    );
  };

  return { sunAt, yolkSkin, inEgg, home, embers, yolkGlow, yolkIn, ambientAt, skyIn };
}

export type Light = ReturnType<typeof createLight>;
