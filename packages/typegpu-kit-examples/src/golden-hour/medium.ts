import { d, std } from 'typegpu';

/** Radius of the ground and height of the air's top above it, in kilometres. */
export const GROUND = 6360;
export const TOP = 100;
export const CROWN = GROUND + TOP;
/** Scattering and extinction per kilometre at sea level, and scale heights in kilometres. */
const RAYLEIGH = d.vec3f(5.802e-3, 13.558e-3, 33.1e-3);
const RAYLEIGH_HEIGHT = 8;
const MIE = 3.996e-3;
const MIE_EXTINCTION = 4.44e-3;
const MIE_HEIGHT = 1.2;
const MIE_G = 0.8;
/** Ozone only absorbs, in a tent of these heights, and keeps the blue hour blue. */
const OZONE = d.vec3f(0.65e-3, 1.881e-3, 0.085e-3);
const OZONE_MIDDLE = 25;
const OZONE_REACH = 15;
/** Share of light the ground sends back, clouds and all. */
export const ALBEDO = d.vec3f(0.24, 0.27, 0.3);
/** The same for the salt that the sitter stands on, which is why shade on it is never dark. */
export const SALT = d.vec3f(0.5, 0.46, 0.42);
export const SUN_RADIUS = 0.004675;

const Medium = d.struct({ rayleigh: d.vec3f, mie: d.f32, extinction: d.vec3f });

export const mediumAt = (height: number, haze: number) => {
  'use gpu';
  const h = std.max(height, 0);
  const rayleigh = RAYLEIGH * std.exp(-h / RAYLEIGH_HEIGHT);
  const dust = std.exp(-h / MIE_HEIGHT) * haze;
  const ozone = OZONE * std.max(1 - std.abs(h - OZONE_MIDDLE) / OZONE_REACH, 0);
  return Medium({
    rayleigh,
    mie: MIE * dust,
    extinction: rayleigh + MIE_EXTINCTION * dust + ozone,
  });
};

/** Squared distance from height `h` to its horizon, exact near the ground where r² is not. */
export const horizonSquared = (h: number) => {
  'use gpu';
  return h * (2 * GROUND + h);
};

/** Height after `t` kilometres along a ray that leaves height `h` with cosine `mu` to the zenith. */
export const heightAlong = (h: number, mu: number, t: number) => {
  'use gpu';
  const c = std.max(horizonSquared(h) + (2 * (GROUND + h) * mu + t) * t, 0);
  return c / (std.sqrt(GROUND * GROUND + c) + GROUND);
};

/** Kilometres to the ground, or -1 for a ray that misses it. */
export const toGround = (h: number, mu: number) => {
  'use gpu';
  const b = (GROUND + h) * mu;
  const disc = b * b - horizonSquared(h);
  return std.select(d.f32(-1), -b - std.sqrt(std.max(disc, 0)), mu < 0 && disc >= 0);
};

/** Where a ray enters and leaves the air, in kilometres; it misses when the second is below 0. */
export const throughAir = (h: number, mu: number) => {
  'use gpu';
  const b = (GROUND + h) * mu;
  const disc = b * b + (TOP - h) * (CROWN + GROUND + h);
  if (disc < 0) {
    return d.vec2f(0, -1);
  }
  const root = std.sqrt(disc);
  return d.vec2f(std.max(-b - root, 0) * std.step(TOP, h), -b + root);
};

/** Cosine to the zenith of the horizon seen from height `h`. */
export const horizonOf = (h: number) => {
  'use gpu';
  return -std.sqrt(horizonSquared(h)) / (GROUND + h);
};

export const rayleighPhase = (cosine: number) => {
  'use gpu';
  return (3 / (16 * Math.PI)) * (1 + cosine * cosine);
};

export const miePhase = (cosine: number) => {
  'use gpu';
  const g2 = MIE_G * MIE_G;
  const base = 1 + g2 - 2 * MIE_G * cosine;
  return (
    ((3 / (8 * Math.PI)) * ((1 - g2) * (1 + cosine * cosine))) / ((2 + g2) * base * std.sqrt(base))
  );
};
