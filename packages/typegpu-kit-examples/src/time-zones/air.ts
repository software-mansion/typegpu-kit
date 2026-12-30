// The planet's air, in kilometres: how thick each gas is at a height, what a ray loses to it, and
// the tables' coordinates. `tables.ts` integrates it

import { d, std, tgpu } from 'typegpu';
import { DEGREE } from './palette.ts';

/** The ground's and the air's outer radius. */
export const GROUND = 6360;
export const TOP = 6460;
/** The height every colleague looks out from. */
export const HEIGHT = 0.25;
/** The longest ray inside the air that starts on the ground. */
const REACH = Math.sqrt(TOP * TOP - GROUND * GROUND);

/** Scattering and absorption per kilometre at the ground, for red, green and blue. */
export const RAYLEIGH = d.vec3f(5.802e-3, 13.558e-3, 33.1e-3);
/** Of haze, with the absorption of Hillaire's published code. */
export const MIE = { scatter: 3.996e-3, absorb: 0.44e-3, forward: 0.8 };
const OZONE = d.vec3f(0.65e-3, 1.881e-3, 0.085e-3);

/** Densities at a height, against the ground's: air, haze and ozone. */
export const densityAt = (height: number) => {
  'use gpu';
  return d.vec3f(
    std.exp(-height / 8),
    std.exp(-height / 1.2),
    std.max(0, 1 - std.abs(height - 25) / 15),
  );
};

/** Light lost per kilometre where the densities are `density`. */
export const lossOf = (density: d.v3f, haze: number) => {
  'use gpu';
  return (
    RAYLEIGH * density.x +
    d.vec3f((MIE.scatter + MIE.absorb) * haze * density.y) +
    OZONE * density.z
  );
};

/** The way from radius `r` to the sphere of `radius` ahead, with the zenith's cosine `mu`, or -1. */
export const wayTo = tgpu.fn(
  [d.f32, d.f32, d.f32],
  d.f32,
)((r, mu, radius) => {
  'use gpu';
  const inside = r * r * (mu * mu - 1) + radius * radius;
  if (inside < 0) {
    return -1;
  }
  const root = std.sqrt(inside);
  return std.select(-r * mu + root, -r * mu - root, radius < r);
});

/** Whether a ray from `r` with the zenith's cosine `mu` runs into the ground. */
export const grounded = (r: number, mu: number) => {
  'use gpu';
  return mu < 0 && r * r * (mu * mu - 1) + GROUND * GROUND >= 0;
};

/**
 * The transmittance table's place for a ray, exact at the limb, as Bruneton and Neyret map it: by
 * the ray's length between the shortest and longest from its height.
 */
export const transmittanceUv = (r: number, mu: number) => {
  'use gpu';
  const rho = std.sqrt(std.max(0, r * r - GROUND * GROUND));
  const far = std.max(0, wayTo(r, mu, TOP));
  const least = TOP - r;
  return d.vec2f((far - least) / std.max(1e-4, rho + REACH - least), rho / REACH);
};

/** The height and zenith cosine a place in the transmittance table stands for. */
export const transmittanceRay = (uv: d.v2f) => {
  'use gpu';
  const rho = REACH * uv.y;
  const r = std.sqrt(rho * rho + GROUND * GROUND);
  const least = TOP - r;
  const far = least + uv.x * (rho + REACH - least);
  const mu = std.select(1, (REACH * REACH - rho * rho - far * far) / (2 * r * far), far > 1e-3);
  return d.vec2f(r, std.clamp(mu, -1, 1));
};

/** The multiple-scattering table's place for a height and the sun's zenith cosine, finest at dusk. */
export const scatteredUv = (r: number, mu: number) => {
  'use gpu';
  return d.vec2f(
    std.sign(mu) * std.sqrt(std.abs(mu)) * 0.5 + 0.5,
    std.saturate((r - GROUND) / (TOP - GROUND)),
  );
};

/** Sun heights run from -20 to 90 degrees through the tables, a third of a degree apart at dusk. */
const DUSK = { middle: -1, spread: 3, low: Math.asinh(-19 / 3), high: Math.asinh(91 / 3) };

/** The place along the tables of a sun `height` degrees up. */
export const sunPlace = (height: number) => {
  'use gpu';
  const v = std.asinh((height - DUSK.middle) / DUSK.spread);
  return std.saturate((v - DUSK.low) / (DUSK.high - DUSK.low));
};

/** The sun's height in degrees at a place along the tables. */
export const sunHeightAt = (place: number) => {
  'use gpu';
  return DUSK.middle + DUSK.spread * std.sinh(std.mix(DUSK.low, DUSK.high, place));
};

/** Gain that keeps twilight, a million times fainter than noon, inside a half float. */
export const twilightGain = (height: number) => {
  'use gpu';
  return std.exp(std.clamp(-height, 0, 20) * 0.6);
};

export const rayleighPhase = (cosine: number) => {
  'use gpu';
  return (3 / (16 * Math.PI)) * (1 + cosine * cosine);
};

/** The haze's forward lobe, after Cornette and Shanks. */
export const miePhase = (cosine: number) => {
  'use gpu';
  const g = MIE.forward;
  const g2 = g * g;
  const lobe = (1 - g2) * (1 + cosine * cosine);
  return ((3 / (8 * Math.PI)) * lobe) / ((2 + g2) * std.pow(1 + g2 - 2 * g * cosine, 1.5));
};

/** A unit direction `height` degrees up and `around` degrees from the sun's bearing. */
export const directionOf = tgpu.fn(
  [d.f32, d.f32],
  d.vec3f,
)((height, around) => {
  'use gpu';
  const up = height * DEGREE;
  const turn = around * DEGREE;
  return d.vec3f(std.cos(up) * std.cos(turn), std.sin(up), std.cos(up) * std.sin(turn));
});
