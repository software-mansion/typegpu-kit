// What the worlds look like: how bright each point of a world is under its sun, with detail that
// goes on for as long as there are dots to draw it with

import { perlin3d } from '@typegpu/noise';
import { d, std, type TgpuRoot } from 'typegpu';
import { createEarth } from './earth.ts';

/** Cells of the noise along each axis before it repeats. */
const NOISE = d.vec3u(32);
const OCTAVES = 10;
/** Noise cells across a world's radius in the first octave. */
const COARSEST = 1.7;
/** The first octave's height, and how much of a height each next one keeps. */
const ROUGHNESS = 0.52;
/** Dot spacings an octave's cells must span to show at all, and in full. */
const RESOLVED = d.vec2f(1.3, 2.8);
const COASTAL = d.vec2f(3, 7);

/** The kinds of worlds. World 0 is ours. */
const [CONTINENTS, STORMS, ICE] = [0, 1, 2];
/** Craters: sizes at once, and cells across a radius for the largest. */
const CRATERS = { sizes: 3, coarsest: 1.35 };

/** Gradient noise: its slope in x, y and z, and its value in w. */
const noise = (p: d.v3f) => {
  'use gpu';
  const cell = std.floor(p);
  const f = p - cell;
  const base = d.vec3i(cell);
  const fade = f * f * f * (f * (f * 6 - 15) + 10);
  const rise = f * f * (f * (f - 2) + 1) * 30;

  const g000 = perlin3d.getJunctionGradientSlot.$(base);
  const g100 = perlin3d.getJunctionGradientSlot.$(base + d.vec3i(1, 0, 0));
  const g010 = perlin3d.getJunctionGradientSlot.$(base + d.vec3i(0, 1, 0));
  const g110 = perlin3d.getJunctionGradientSlot.$(base + d.vec3i(1, 1, 0));
  const g001 = perlin3d.getJunctionGradientSlot.$(base + d.vec3i(0, 0, 1));
  const g101 = perlin3d.getJunctionGradientSlot.$(base + d.vec3i(1, 0, 1));
  const g011 = perlin3d.getJunctionGradientSlot.$(base + d.vec3i(0, 1, 1));
  const g111 = perlin3d.getJunctionGradientSlot.$(base + d.vec3i(1, 1, 1));

  const v000 = std.dot(g000, f);
  const v100 = std.dot(g100, f - d.vec3f(1, 0, 0));
  const v010 = std.dot(g010, f - d.vec3f(0, 1, 0));
  const v110 = std.dot(g110, f - d.vec3f(1, 1, 0));
  const v001 = std.dot(g001, f - d.vec3f(0, 0, 1));
  const v101 = std.dot(g101, f - d.vec3f(1, 0, 1));
  const v011 = std.dot(g011, f - d.vec3f(0, 1, 1));
  const v111 = std.dot(g111, f - d.vec3f(1, 1, 1));

  // Each corner's value and slope, blended along x, then y, then z
  const low = std.mix(d.vec4f(g000, v000), d.vec4f(g100, v100), fade.x);
  const lowNorth = std.mix(d.vec4f(g010, v010), d.vec4f(g110, v110), fade.x);
  const high = std.mix(d.vec4f(g001, v001), d.vec4f(g101, v101), fade.x);
  const highNorth = std.mix(d.vec4f(g011, v011), d.vec4f(g111, v111), fade.x);
  const lowBoth = std.mix(low, lowNorth, fade.y);
  const highBoth = std.mix(high, highNorth, fade.y);
  const both = std.mix(lowBoth, highBoth, fade.z);

  const alongX = std.mix(
    std.mix(v100 - v000, v110 - v010, fade.y),
    std.mix(v101 - v001, v111 - v011, fade.y),
    fade.z,
  );
  const alongY = std.mix(lowNorth.w - low.w, highNorth.w - high.w, fade.z);
  const alongZ = highBoth.w - lowBoth.w;
  return d.vec4f(both.xyz + rise * d.vec3f(alongX, alongY, alongZ), both.w);
};

/** Craters of one size, a cell apart: their slope in x, y and z, and height in w. */
const craters = (p: d.v3f) => {
  'use gpu';
  const corner = std.floor(p - 0.5);
  let sum = d.vec4f();
  for (let k = d.u32(0); k < 8; k++) {
    const cell = corner + d.vec3f(d.vec3u(k & 1, (k >>> 1) & 1, k >>> 2));
    const seed = perlin3d.getJunctionGradientSlot.$(d.vec3i(cell));
    const away = p - (cell + 0.5 + seed.yzx * 0.24);
    const radius = 0.2 + 0.24 * std.abs(seed.x);
    const far = std.length(away);
    const x = far / radius;
    if (x < 1.5) {
      // A flat floor, a steep wall up to the rim, and a slope that runs out
      const wall = std.smoothstep(0.55, 0.95, x);
      const apron = std.smoothstep(0.95, 1.5, x);
      const rise = std.select(d.f32(0), d.f32(1), x > 0.55 && x < 0.95) * 2.6;
      const fall = std.select(d.f32(0), d.f32(1), x >= 0.95) * -0.75 * (1 - apron);
      const floor = std.select(d.f32(0), (wall - 1) * 0.5, x < 0.95);
      sum += d.vec4f((away / std.max(far, 1e-4)) * (rise + fall), floor);
    }
  }
  return sum;
};

/** The worlds' looks, and what fills the noise they read. */
export function createTerrain(root: TgpuRoot) {
  const cache = perlin3d.staticCache({ root, size: NOISE });
  const earth = createEarth(root);

  /**
   * How bright a world is at `p` on its unit sphere, from 0 to 1. `spacing` is how far apart its
   * dots are there, which limits the detail.
   */
  const light = (p: d.v3f, world: number, spacing: number, sun: d.v3f, relief: number) => {
    'use gpu';
    const kind = world % 4;
    const place = d.vec3f(
      d.f32(world % 7) * 4.3 + 9,
      d.f32(world % 5) * 5.7 + 9,
      d.f32(world) * 3.1 + 9,
    );
    let height = d.f32(0);
    /** The height without its broadest hills, which would bend the coasts of a known map. */
    let detail = d.f32(0);
    let slope = d.vec3f();
    let size = d.f32(COARSEST);
    let tall = d.f32(0.6);
    for (let k = 0; k < OCTAVES; k++) {
      const shown = std.smoothstep(RESOLVED.x, RESOLVED.y, 1 / (size * spacing));
      if (shown <= 0) {
        break;
      }
      const n = noise(p * size + place);
      height += n.w * tall * shown;
      if (k > 1) {
        // Only what several dots can draw, or the coast breaks up into specks
        detail += n.w * tall * std.smoothstep(COASTAL.x, COASTAL.y, 1 / (size * spacing));
      }
      slope += n.xyz * (tall * size * shown);
      size *= 2.02;
      tall *= ROUGHNESS;
    }

    let rough = slope - p * std.dot(slope, p);
    const day = std.smoothstep(-0.1, 0.3, std.dot(p, sun));
    let albedo = d.f32(1);
    let tilt = d.f32(0);

    if (kind === CONTINENTS) {
      let ground = height * 1.4 + 0.02;
      tilt = 0.4;
      if (world === 0) {
        ground = (earth.landAt(p) - 0.5) * 0.8 + detail * 0.6;
        tilt = 0.2;
      }
      // Mountains tilt away from the sun. The sea is flat
      const land = std.smoothstep(-0.012, 0.012, ground);
      const shallows = std.exp(std.min(ground, 0) * 22) * (1 - land);
      albedo = std.mix(0.13 + 0.26 * shallows, 0.8, land);
      tilt *= land;
    } else if (kind === STORMS) {
      // Each has its own axis
      const spin = d.f32(world) * 1.9;
      const axis = std.normalize(d.vec3f(std.sin(spin) * 0.6, 1, std.cos(spin) * 0.3));
      const band = std.sin((std.dot(p, axis) + height * 0.2) * 15);
      albedo = std.mix(0.17, 0.98, std.smoothstep(-0.55, 0.55, band));
      tilt = 0.08;
    } else if (kind === ICE) {
      const wide = std.abs(noise(p * 2.1 + place.zxy).w);
      const fine = std.abs(noise(p * 6.3 + place.yzx).w);
      const cracks = std.min(
        std.smoothstep(0.012, 0.075, wide),
        std.smoothstep(0, 0.07, fine) + 0.35,
      );
      albedo = std.mix(0.1, 1, cracks);
      tilt = 0.12;
    } else {
      let bowls = d.vec4f();
      let across = d.f32(CRATERS.coarsest);
      for (let k = 0; k < CRATERS.sizes; k++) {
        const shown = std.smoothstep(RESOLVED.x, RESOLVED.y, 0.6 / (across * spacing));
        if (shown <= 0) {
          break;
        }
        bowls += craters(p * across + place) * shown;
        across *= 3.1;
      }
      const seas = std.smoothstep(-0.02, 0.1, noise(p * 1.3 + place.yzx).w);
      albedo = (1 - 0.3 * seas) * (1 + bowls.w * 0.9);
      rough += (bowls.xyz - p * std.dot(bowls.xyz, p)) * 2.2;
      tilt = 0.2;
    }

    const normal = std.normalize(p - rough * (tilt * relief));
    const lit = std.saturate(std.dot(normal, sun) * 1.15 + 0.06) * day;
    return std.saturate(lit * albedo);
  };

  return { light, inject: cache.inject };
}
export type Terrain = ReturnType<typeof createTerrain>;
