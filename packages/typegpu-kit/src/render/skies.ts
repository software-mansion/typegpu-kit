/**
 * Skies to see, bake and light by: a clear sky with its sun by the hour, stars, a studio and a
 * gradient, each a `'use gpu'` function from a direction to its light. `background` draws one
 * behind a scene, and `environment` bakes one into light and reflections.
 *
 * @module
 * @binds 0 storage: `sky`, `studio`, `stars` and the sun functions read only their arguments
 * @records `background`'s drawing, added to passes, after the opaque drawings
 */

import * as cameras from '../cameras.ts';
import * as passes from '../passes.ts';
import { settings as lightSettings } from './shading.ts';
import { randf } from '@typegpu/noise';
import { d, std, tgpu } from 'typegpu';

const PI = Math.PI;

/** This is a `'use gpu'` function from a unit direction to the light arriving from it. */
export type LightFrom = (direction: d.v3f) => d.v3f;

/**
 * Returns a radiance in the lighting's sky gradient, which `shading.hemisphere` blends from
 * `skyBottom` to `skyTop`. Baked, it lights a matte surface as `hemisphere` does while
 * `skyBottom` is at least a fifth of `skyTop`; below that, surfaces facing down get more. Pipe
 * `light.inject()` into it.
 */
export const gradient = (direction: d.v3f) => {
  'use gpu';
  const env = lightSettings();
  return skyGradient(direction, env.skyBottom, env.skyTop) * env.skyIntensity;
};

const skyGradient = (direction: d.v3f, ground: d.v3f, zenith: d.v3f) => {
  'use gpu';
  const middle = (zenith + ground) * 0.5;
  const half = (zenith - ground) * 0.5;
  // A linear sky convolves to two thirds of its slope
  return std.max(middle + half * (1.5 * direction.y), d.vec3f());
};

// The atmosphere in kilometres, after Hillaire's 2020 Earth model
const EARTH = 6360;
const TOP = 6460;
const EYE = 0.1;
const RAYLEIGH = d.vec3f(5.802e-3, 13.558e-3, 33.1e-3);
const RAYLEIGH_HEIGHT = 8;
const MIE = 3.996e-3;
const MIE_EXTINCTION = 4.44e-3;
const MIE_HEIGHT = 1.2;
const MIE_G = 0.8;
const OZONE = d.vec3f(0.65e-3, 1.881e-3, 0.085e-3);
const VIEW_STEPS = 16;
const SUN_STEPS = 6;
const GROUND = d.vec3f(0.1, 0.09, 0.08);

/** Returns the extinction per kilometre at height `h` above the ground. */
const extinctionAt = (h: number) => {
  'use gpu';
  const ozone = std.max(1 - std.abs(h - 25) / 15, 0);
  return (
    RAYLEIGH * std.exp(-h / RAYLEIGH_HEIGHT) +
    d.vec3f(MIE_EXTINCTION * std.exp(-h / MIE_HEIGHT)) +
    OZONE * ozone
  );
};

/** Returns the distance from a point at radius `r` along `mu`, the cosine from up, to the top. */
const toTop = (r: number, mu: number) => {
  'use gpu';
  const below = (r - TOP) * (r + TOP);
  return -r * mu + std.sqrt(std.max(r * r * mu * mu - below, 0));
};

/** Returns the distance to the ground, or -1 where the ray misses it. */
const toGround = (r: number, mu: number) => {
  'use gpu';
  const disc = r * r * (mu * mu - 1) + EARTH * EARTH;
  if (mu >= 0 || disc < 0) return d.f32(-1);
  return -r * mu - std.sqrt(disc);
};

/** Returns the share of sunlight that reaches radius `r` with the sun at cosine `mu` from up. */
const sunThrough = (r: number, mu: number) => {
  'use gpu';
  if (toGround(r, mu) >= 0) return d.vec3f();
  const length = toTop(r, mu);
  const step = length / SUN_STEPS;
  let depth = d.vec3f();
  for (let i = 0; i < SUN_STEPS; i++) {
    const t = (d.f32(i) + 0.5) * step;
    const height = std.sqrt(r * r + t * t + 2 * r * mu * t) - EARTH;
    depth += extinctionAt(height) * step;
  }
  return std.exp(depth * -1);
};

/**
 * Returns the light that has already scattered twice or more, with the sun at cosine `mu` from up:
 * Hillaire's multiple scattering, fitted to this atmosphere.
 */
const scattered = (mu: number) => {
  'use gpu';
  const slant = std.max(mu + 0.1213, 1e-3);
  return d.vec3f(0.0253, 0.0338, 0.0545) * std.exp(d.vec3f(-0.2917, -0.3158, -0.3144) / slant);
};

/**
 * Returns the colour of sunlight at the ground with the sun in `direction`, for a sun of
 * intensity 1 above the atmosphere: white overhead, orange low and black below the horizon. Set
 * the lighting's `sunColor` to it with `daylight`. It runs on the CPU and in shaders.
 */
export const sunColor = (direction: d.v3f) => {
  'use gpu';
  const towards = std.normalize(direction);
  return sunThrough(EARTH + EYE, towards.y);
};

/**
 * Returns the light of a clear sky from Rayleigh and Mie scattering with ozone, lit by the
 * lighting's sun: `sunDirection`, and `sunIntensity` above the atmosphere. Below the horizon it
 * shows dark ground through haze. The lighting's sky gradient adds beneath, so it alone remains
 * at night. It draws no sun disc. Pipe `light.inject()` into it.
 */
export const daylight = (direction: d.v3f) => {
  'use gpu';
  const env = lightSettings();
  return sky(
    direction,
    env.sunDirection,
    env.sunIntensity,
    env.skyBottom * env.skyIntensity,
    env.skyTop * env.skyIntensity,
  );
};

/** Adds clear-sky scattering from the sun to a ground-to-zenith gradient. */
export const sky = (
  direction: d.v3f,
  sunDir: d.v3f,
  intensity: number,
  ground: d.v3f,
  zenith: d.v3f,
) => {
  'use gpu';
  const sun = std.normalize(sunDir);
  const view = std.normalize(direction);
  const r = EARTH + EYE;
  const hit = toGround(r, view.y);
  const length = std.select(toTop(r, view.y), hit, hit >= 0);

  const mu = std.dot(view, sun);
  const rayleighPhase = (3 / (16 * PI)) * (1 + mu * mu);
  const g2 = MIE_G * MIE_G;
  const miePhase =
    ((3 / (8 * PI)) * ((1 - g2) * (1 + mu * mu))) /
    ((2 + g2) * std.pow(std.max(1 + g2 - 2 * MIE_G * mu, 1e-4), 1.5));

  let light = d.vec3f();
  let depth = d.vec3f();
  for (let i = 0; i < VIEW_STEPS; i++) {
    // Square spacing puts more steps near the eye, where the air is dense
    const near = d.f32(i) / VIEW_STEPS;
    const far = d.f32(i + 1) / VIEW_STEPS;
    const t = length * (near + far) * (near + far) * 0.25;
    const step = length * (far * far - near * near);
    const position = d.vec3f(0, r, 0) + view * t;
    const radius = std.length(position);
    const height = radius - EARTH;
    const extinction = extinctionAt(height);
    const air = RAYLEIGH * std.exp(-height / RAYLEIGH_HEIGHT);
    const dust = MIE * std.exp(-height / MIE_HEIGHT);
    const above = std.dot(position, sun) / radius;
    const once = (air * rayleighPhase + dust * miePhase) * sunThrough(radius, above);
    const added = once + (air + dust) * scattered(above);
    light += std.exp((depth + extinction * (step * 0.5)) * -1) * added * step;
    depth += extinction * step;
  }

  // The ground reflects the sun that reaches it, seen through the haze
  const lit = GROUND * sunThrough(d.f32(EARTH), sun.y) * std.max(sun.y, 0) * std.exp(depth * -1);
  const seen = std.select(d.vec3f(), lit, hit >= 0);
  // Sunlight of intensity 1 lights a white matte surface to 1, which is π times its irradiance
  return (light * PI + seen) * intensity + skyGradient(direction, ground, zenith);
};

/** The lights of `studio`: which way each hangs, half its width and height there, and its light. */
const PANELS = /* @__PURE__ */ [
  { towards: d.vec3f(0, 1, 0), size: d.vec2f(0.35, 0.25), light: 2.5 },
  { towards: d.vec3f(-0.77, 0.5, 0.4), size: d.vec2f(0.3, 0.6), light: 2.5 },
  { towards: d.vec3f(0.86, 0.35, 0.37), size: d.vec2f(0.12, 0.7), light: 2.5 },
  { towards: d.vec3f(0.35, 0.3, -0.89), size: d.vec2f(0.5, 0.15), light: 2 },
].map(({ towards, ...panel }) => {
  const front = std.normalize(towards);
  const right = std.normalize(
    std.cross(d.vec3f(0, front.y > 0.99 ? 0 : 1, front.y > 0.99 ? 1 : 0), front),
  );
  return { ...panel, front, right, up: std.cross(front, right) };
});

/**
 * Returns the light of a photographer's studio: a softbox overhead, one at each side and one
 * behind, in a grey room with a darker floor. It gives metal and gloss something to reflect without
 * a file to load, and a white matte surface facing up about 0.7, which leaves room for the
 * lighting's sun as the key light. It reads no lighting: `sky.add(skies.studio)`.
 */
export const studio = (direction: d.v3f) => {
  'use gpu';
  let light = d.vec3f(std.mix(0.08, 0.22, std.smoothstep(-0.3, 0.6, direction.y)));
  for (const panel of tgpu.unroll(PANELS)) {
    const ahead = std.dot(direction, panel.front);
    const at = d.vec2f(std.dot(direction, panel.right), std.dot(direction, panel.up));
    const inside = std.smoothstep(
      d.vec2f(),
      d.vec2f(0.06),
      panel.size - std.abs(at / std.max(ahead, 1e-3)),
    );
    if (ahead > 0) light += panel.light * inside.x * inside.y;
  }
  return light;
};

/** The cosine from the sun's centre where its disc's bright core ends. */
const SUN_CORE = 0.99999;

/**
 * Returns the sun's disc in `direction`, 0.5° across with a soft edge, at the lighting's sun
 * colour and intensity times `brightness`. Add it to a background's function. Pipe
 * `light.inject()` into it.
 */
export const sunDisc = (direction: d.v3f, brightness: number) => {
  'use gpu';
  const env = lightSettings();
  const cosine = std.dot(std.normalize(direction), std.normalize(env.sunDirection));
  const inside = std.smoothstep(0.99996, SUN_CORE, cosine);
  return env.sunColor * (env.sunIntensity * d.f32(brightness) * inside);
};

/** Where `sunColor` reaches 0: the horizon's cosine from up at the eye, as an f32. */
const HORIZON = Math.fround(-Math.sqrt(1 - (EARTH / (EARTH + EYE)) ** 2));
/** The width of the sun's bright core, 0.5°, which near the horizon spans this much cosine. */
const SUN_WIDTH = 2 * Math.acos(SUN_CORE);

/**
 * Returns how much of the sun's disc shows over the horizon, from 1 down to 0 as it sets across
 * its bright core, ending where `sunColor` reaches 0. Multiply the lighting's `sunColor` by it for
 * a gradual sunset. It runs on the CPU and in shaders.
 */
export const sunShown = (direction: d.v3f) => {
  'use gpu';
  return std.smoothstep(HORIZON, HORIZON + SUN_WIDTH, std.normalize(direction).y);
};

/**
 * Returns a unit direction towards the sun at `hour`, from 0 to 24 in local solar time, at
 * `latitude` and with the sun's `declination`, both in radians: about 0.41 at midsummer in the
 * north, 0 at the equinoxes and −0.41 at midwinter. +X points east, +Y up and +Z south, so the sun
 * rises in +X and, north of the tropics, stands in +Z at noon. Turn the compass with
 * `environment.turn`. Below the horizon the direction points down. It runs on the CPU and in
 * shaders.
 */
export const sunAt = (hour: number, latitude: number, declination: number) => {
  'use gpu';
  const angle = (hour - 12) * (PI / 12);
  const sinLatitude = std.sin(latitude);
  const cosLatitude = std.cos(latitude);
  const sinDeclination = std.sin(declination);
  const cosDeclination = std.cos(declination);
  return d.vec3f(
    -cosDeclination * std.sin(angle),
    sinLatitude * sinDeclination + cosLatitude * cosDeclination * std.cos(angle),
    sinLatitude * cosDeclination * std.cos(angle) - cosLatitude * sinDeclination,
  );
};

/** This schema holds what `stars` finds in a direction: a star's disc there and its randoms. */
export const Star = d.struct({
  /** Rises from 0 to 1 at the centre of a star's disc, 0 where no star is. */
  disc: d.f32,
  /** Holds three random values from 0 to 1, fixed per star, for its brightness, tint and phase. */
  seed: d.vec3f,
});

export interface StarsOptions {
  /** Sets the cells along each edge of a cube around the eye; each holds a star or none. Default 96. */
  readonly cells?: number;
  /** Sets the share of cells that hold a star. Default 0.2. */
  readonly chance?: number;
  /** Sets the radius of a star's disc in pixels, at any resolution. Default 0.8. */
  readonly size?: number;
}

/**
 * Returns a `'use gpu'` function that finds the star in a direction: at most one per cell of a cube
 * around the eye, with a Gaussian disc of radius `size` pixels wherever the direction is drawn.
 * Shape the light from its `seed`, as in `tint * pow(star.seed.x, 6) * star.disc`. Call it only in
 * a fragment shader, since the disc's size reads derivatives.
 *
 * @returns a `'use gpu'` function from a unit direction to the `Star` there
 */
export function stars(options: StarsOptions = {}): (direction: d.v3f) => d.Infer<typeof Star> {
  const { cells = 96, chance = 0.2, size = 0.8 } = options;
  const star = (direction: d.v3f) => {
    'use gpu';
    // The grid jumps where neighbouring pixels fall on different faces, so its footprint comes
    // from the direction's derivatives, projected onto this pixel's face
    const dx = std.dpdx(direction);
    const dy = std.dpdy(direction);
    const away = std.abs(direction);
    let side = d.vec3f(direction.x, direction.z, direction.y);
    let sideX = d.vec3f(dx.x, dx.z, dx.y);
    let sideY = d.vec3f(dy.x, dy.z, dy.y);
    let face = std.select(d.f32(4), d.f32(5), direction.y < 0);
    if (away.x >= away.y && away.x >= away.z) {
      side = d.vec3f(direction.y, direction.z, direction.x);
      sideX = d.vec3f(dx.y, dx.z, dx.x);
      sideY = d.vec3f(dy.y, dy.z, dy.x);
      face = std.select(d.f32(0), d.f32(1), direction.x < 0);
    } else if (away.z >= away.y) {
      side = d.vec3f(direction.x, direction.y, direction.z);
      sideX = d.vec3f(dx.x, dx.y, dx.z);
      sideY = d.vec3f(dy.x, dy.y, dy.z);
      face = std.select(d.f32(2), d.f32(3), direction.z < 0);
    }
    // `uv` is the side's first two components over the absolute third
    const sign = std.sign(side.z);
    const major = std.abs(side.z);
    const uv = side.xy / major;
    const uvX = (sideX.xy - uv * (sideX.z * sign)) / major;
    const uvY = (sideY.xy - uv * (sideY.z * sign)) / major;

    const grid = (uv * 0.5 + 0.5) * cells;
    const cell = std.floor(grid);
    randf.seed3(d.vec3f(cell, face));
    const present = randf.sample() < chance;
    const at = d.vec2f(randf.sample(), randf.sample()) * 0.8 + 0.1;
    const seed = d.vec3f(randf.sample(), randf.sample(), randf.sample());

    const footprint = (std.abs(uvX) + std.abs(uvY)) * (0.5 * cells);
    const pixel = std.max(footprint.x, footprint.y);
    const off = std.length(grid - cell - at) / (pixel * size);
    const disc = std.select(d.f32(0), std.exp(-off * off), present);
    return Star({ disc, seed });
  };
  return star;
}

type Screen = d.Infer<typeof passes.ScreenVertex>;

/** Configures a background. */
export interface BackgroundOptions {
  /** Labels its pipelines in GPU captures. Default `'sky background'`. */
  readonly label?: string;
}

/** A full-screen triangle on the far plane, at `far`, the depth the target is cleared to. */
const farPlane = (far: number) => {
  const farAt = (vertexIndex: number, _instanceIndex: number) => {
    'use gpu';
    const x = std.select(d.f32(-1), d.f32(3), vertexIndex === 1);
    const y = std.select(d.f32(-1), d.f32(3), vertexIndex === 2);
    return passes.ScreenVertex({
      position: d.vec4f(x, y, far, 1),
      uv: d.vec2f(x * 0.5 + 0.5, 0.5 - y * 0.5),
    });
  };
  return farAt;
};

/**
 * Makes a drawing that fills every pixel left uncovered with the light from its direction through
 * the scene's camera. It lies on the far plane and tests depth without writing it, so add it after
 * the opaque drawings, where early depth testing skips covered pixels, and before translucent ones.
 * It writes only colour: every other output, such as TAA's motion, keeps its clear value, as where
 * nothing drew. Depth must clear to 1, as it does by default, or to 0 in a pass with
 * `reversed: true`. Pipe the function's fills in, such as `tgpu.fn(f).pipe(sky.inject())`.
 *
 * @param lightFrom a `'use gpu'` function from a direction to its light, such as `environment.backdrop`
 * @returns a drawing for `scene.add`
 */
export function background(lightFrom: LightFrom, options: BackgroundOptions = {}): passes.Drawing {
  const pixelOf = (screen: Screen) => {
    'use gpu';
    const ndc = d.vec2f(screen.uv.x * 2 - 1, 1 - screen.uv.y * 2);
    const ray = cameras.rayOf(cameras.current.$, ndc);
    return d.vec4f(lightFrom(ray.direction), 1);
  };
  return (pass) =>
    passes.drawing({
      label: options.label ?? 'sky background',
      ...passes.fullScreen,
      at: farPlane(pass.reversed ? 0 : 1),
      pixelOf,
      only: 'color',
      depthStencil: {
        depthWriteEnabled: false,
        depthCompare: pass.reversed ? 'greater-equal' : 'less-equal',
      },
    })(pass);
}
