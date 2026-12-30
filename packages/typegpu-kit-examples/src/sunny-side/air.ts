import { d, std } from 'typegpu';

/** Kilometres from the planet's centre to its ground and to the top of its air. */
export const GROUND = 6360;
export const TOP = 6460;
/** Thickness of the air in kilometres. */
export const DEPTH = TOP - GROUND;
/** Ozone sits in a layer round this altitude, thinning to nothing this far above and below. */
const OZONE = { altitude: 25, spread: 15 };

/** What the air is made of. Coefficients are per kilometre at the ground, for red, green, blue. */
export const Air = d.struct({
  rayleigh: d.vec3f,
  /** Kilometres in which the molecules thin by a factor of e. */
  rayleighHeight: d.f32,
  mie: d.vec3f,
  mieHeight: d.f32,
  mieAbsorbs: d.vec3f,
  /** How far the haze throws light forward, from 0 for evenly to 1. */
  forward: d.f32,
  ozone: d.vec3f,
  albedo: d.f32,
});

export interface AirMix {
  /** Multiplies the Earth's haze. */
  readonly haze: number;
  /** From the Earth at 0 to Venus at 1. */
  readonly venus: number;
}

const EARTH = {
  rayleigh: [0.005802, 0.013558, 0.0331],
  mie: [0.003996, 0.003996, 0.003996],
  mieAbsorbs: [0.00044, 0.00044, 0.00044],
  ozone: [0.00065, 0.001881, 0.000085],
  rayleighHeight: 8,
  mieHeight: 1.2,
  forward: 0.8,
  albedo: 0.3,
} as const;

/** A sulphuric haze several times deeper than ours, whose droplets absorb blue and violet. */
const VENUS = {
  rayleigh: [0.007, 0.01, 0.014],
  mie: [0.15, 0.1, 0.04],
  mieAbsorbs: [0.002, 0.05, 0.13],
  ozone: [0, 0, 0],
  rayleighHeight: 10,
  mieHeight: 5,
  forward: 0.74,
  albedo: 0.5,
} as const;

type Three = readonly [number, number, number];

export function mixAir({ haze, venus }: AirMix): d.InferInput<typeof Air> {
  const mix = (a: number, b: number) => a + (b - a) * venus;
  const mix3 = (a: Three, b: Three, by = 1) =>
    d.vec3f(mix(a[0] * by, b[0]), mix(a[1] * by, b[1]), mix(a[2] * by, b[2]));
  return {
    rayleigh: mix3(EARTH.rayleigh, VENUS.rayleigh),
    rayleighHeight: mix(EARTH.rayleighHeight, VENUS.rayleighHeight),
    mie: mix3(EARTH.mie, VENUS.mie, haze),
    mieHeight: mix(EARTH.mieHeight, VENUS.mieHeight),
    mieAbsorbs: mix3(EARTH.mieAbsorbs, VENUS.mieAbsorbs, haze),
    forward: mix(EARTH.forward, VENUS.forward),
    ozone: mix3(EARTH.ozone, VENUS.ozone),
    albedo: mix(EARTH.albedo, VENUS.albedo),
  };
}

/** Scattering by molecules and by haze, and everything a kilometre of air takes from a ray. */
export const Medium = d.struct({ rayleigh: d.vec3f, mie: d.vec3f, extinction: d.vec3f });

export const mediumAt = (air: d.InferGPU<typeof Air>, altitude: number) => {
  'use gpu';
  const rayleigh = air.rayleigh * std.exp(-altitude / air.rayleighHeight);
  const thin = std.exp(-altitude / air.mieHeight);
  const mie = air.mie * thin;
  const layer = std.max(0, 1 - std.abs(altitude - OZONE.altitude) / OZONE.spread);
  const extinction = rayleigh + mie + air.mieAbsorbs * thin + air.ozone * layer;
  return Medium({ rayleigh, mie, extinction });
};

/** Kilometres along a ray at `altitude`, whose direction has the upward part `mu`, to a shell. */
export const toTop = (altitude: number, mu: number) => {
  'use gpu';
  const r = GROUND + altitude;
  // (TOP² - r²) factored, as f32 squares of a planet's radius lose the metres
  const inside = r * r * mu * mu + (DEPTH - altitude) * (TOP + r);
  return std.max(0, std.sqrt(std.max(0, inside)) - r * mu);
};

/** As `toTop`, to the ground, or -1 for a ray that misses it. */
export const toGround = (altitude: number, mu: number) => {
  'use gpu';
  const r = GROUND + altitude;
  const inside = r * r * mu * mu - altitude * (GROUND + r);
  if (inside < 0 || mu >= 0) return -1;
  return std.max(0, -r * mu - std.sqrt(inside));
};

/** Altitude after `t` kilometres of a ray. */
export const climb = (altitude: number, mu: number, t: number) => {
  'use gpu';
  const r = GROUND + altitude;
  const rise = t * t + 2 * r * mu * t;
  return altitude + rise / (std.sqrt(std.max(1, r * r + rise)) + r);
};

export const phaseRayleigh = (cos: number) => {
  'use gpu';
  return (3 / (16 * Math.PI)) * (1 + cos * cos);
};

/** Cornette-Shanks, Henyey-Greenstein's lobe with a physical backside. */
export const phaseMie = (cos: number, g: number) => {
  'use gpu';
  const g2 = g * g;
  const lobe = (1 - g2) * (1 + cos * cos);
  return ((3 / (8 * Math.PI)) * lobe) / ((2 + g2) * (1 + g2 - 2 * g * cos) ** 1.5);
};
