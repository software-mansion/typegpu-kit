/**
 * Lights surfaces with the light around them: an HDR panorama, a cube map or a sky you write.
 * `bake` turns a source into a cube of reflections at up to six roughness levels and nine spherical
 * harmonics of diffuse light, in the caller's encoder.
 *
 * @module
 */

import { encoderOf, type Frame } from '../frames.ts';
import type * as passes from '../passes.ts';
import * as pipelines from '../pipelines.ts';
import type * as profiler from '../profiler.ts';

import { unfilled, type Inject, type Produces } from '../inject.ts';
import { memo } from '../memo.ts';
import * as workgroup from '../workgroup.ts';
import type { FloatTexture } from '../targets.ts';
import type { HdrImage } from '../images.ts';
import {
  d,
  isTexture,
  std,
  tgpu,
  type TgpuBindGroup,
  type TgpuCommandEncoder,
  type TgpuComputePipeline,
  type TgpuRoot,
  type TgpuTexture,
  type TgpuUniform,
} from 'typegpu';
import {
  Air,
  haze,
  Material,
  Point,
  reflectionOf,
  settings as lightSettings,
  surrounded,
} from './shading.ts';
import * as skies from './skies.ts';

/** This schema holds what changes how the environment looks without a new bake. */
export const Settings = d.struct({
  /** Multiplies every light the environment gives: diffuse, reflections and background. */
  intensity: d.f32,
  /** Turns the environment about the vertical axis, in radians, carrying +X towards +Z. */
  rotation: d.f32,
  /**
   * Sets the background's sharpness, from 0 for the sharpest reflection level to 1 for the
   * roughest.
   */
  blur: d.f32,
});

/** The defaults give intensity 1, no rotation and a sharp background. */
export const defaults: d.Infer<typeof Settings> = { intensity: 1, rotation: 0, blur: 0 };

/**
 * This is what `add` takes: a texture, a texture handle (`{ output }`) such as a sampled target or
 * video feed, or a `'use gpu'` function with its fills piped in. A texture holds a 2D panorama in
 * equirectangular projection, or a cube with six layers in WebGPU's order. A panorama has +Y up,
 * its centre facing +X and its left quarter facing −Z, as Blender writes it. Its format must be
 * filterable, such as `rgba16float`.
 */
export type Source = FloatTexture | Produces<FloatTexture> | skies.LightFrom;

/** This is a source made ready to bake by `add`. */
export interface Prepared {
  readonly '~prepared': true;
}

export interface Options {
  /**
   * Sets the side of each cube face in texels, a power of two from 16 to 2048. Default 256.
   */
  readonly size?: number;
  /** Sets the samples per texel for rough reflections, from 1. Default 64. */
  readonly samples?: number;
  /** Sets initial values over `defaults`. Default `defaults`, with intensity 1, rotation 0 and blur 0. */
  readonly settings?: Partial<d.InferInput<typeof Settings>>;
}

export interface Environment extends Disposable {
  /**
   * Holds `defaults` with overrides from `settings`. Shaders read it at every lookup, so a new
   * value needs no bake.
   */
  readonly settings: TgpuUniform<typeof Settings>;
  /** Provides the cube of radiance from the last bake, with every mip level. */
  readonly radiance: TgpuTexture<{ size: [number, number, 6]; format: 'rgba16float' }>;
  /**
   * Provides the cube of reflections, mirror sharp at level 0 and rougher at each level down to
   * roughness 1 at the last.
   */
  readonly reflections: TgpuTexture<{ size: [number, number, 6]; format: 'rgba16float' }>;
  /** Samples reflected radiance from this environment in `direction` at `roughness` (0 to 1). */
  readonly reflection: typeof reflection;
  /** Evaluates diffuse irradiance from this environment's spherical harmonics along `normal`. */
  readonly irradiance: typeof irradiance;
  /**
   * Fills `lighting`'s `ambient` hook with diffuse light and reflections from this environment:
   * `lighting.create(root, { shading: { ambient: sky.ambient } })`.
   */
  readonly ambient: (material: Material, point: Point) => d.v3f;
  /**
   * Fills `lighting`'s `fog` hook with fog in this environment's colours, by `fogDensity`:
   * `shading: { ambient: sky.ambient, fog: sky.fog }`.
   */
  readonly fog: (point: Point) => Air;
  /**
   * Makes a source ready to bake. A 2D texture is read as a panorama in equirectangular projection
   * and a 6-layer texture as a cube, each through a bind group; a function gets a kernel of its
   * own. Throws for other layer counts.
   */
  add(source: Source): Prepared;
  /**
   * Records the bake of a source added to this environment into one compute pass of `target`, a
   * frame or an encoder. Pipelines that read the environment see it in later passes.
   */
  bake(target: Frame | TgpuCommandEncoder, source: Prepared, options?: profiler.Timed): void;
  /**
   * Draws the environment at `settings.blur` where nothing else drew, as `skies.background`
   * does. Add it after the opaque drawings.
   */
  background(options?: skies.BackgroundOptions): passes.Drawing;
  /**
   * Fills `environment.reflection`, `irradiance`, `backdrop`, `ambient` and `fog` for
   * pipelines created from the configuration it is piped into.
   */
  inject(): Inject;
  /** Compiles the bake kernels and those of every added function. */
  initAsync(compile?: pipelines.Compile): Promise<void>;
  /** Destroys the cubes and the harmonics buffer. */
  destroy(): void;
}

const missing = unfilled('an environment', 'sky', 'an `environment.create`');
/** Holds nine spherical harmonics of light, the colour in `xyz`. */
const Harmonics = d.arrayOf(d.vec4f, 9);
const settingsOf = tgpu.accessor(Settings, missing);
const harmonics = tgpu.accessor(Harmonics, missing);
const cube = tgpu.accessor(d.textureCube(d.f32), missing);
const smooth = tgpu.accessor(d.sampler(), missing);

const PI = Math.PI;

/**
 * Turns `direction` by `rotation` radians about the vertical, carrying +X towards +Z, as the
 * `rotation` setting turns the environment. Turn a direction in the panorama's frame, such as
 * `clip`'s sun, to find it in the world. Also runs on the CPU.
 */
export const turn = (direction: d.v3f, rotation: number) => {
  'use gpu';
  const c = std.cos(rotation);
  const s = std.sin(rotation);
  return d.vec3f(c * direction.x - s * direction.z, direction.y, s * direction.x + c * direction.z);
};

/** Turns a direction into the environment's frame, against `rotation`. */
const turned = (direction: d.v3f) => {
  'use gpu';
  return turn(direction, -settingsOf.$.rotation);
};

/**
 * Returns the light arriving from `direction` blurred to `roughness`, from 0 for a mirror to 1,
 * times `intensity`. Pipelines read it through `sky.inject()`.
 */
export const reflection = (direction: d.v3f, roughness: number) => {
  'use gpu';
  // The last level has roughness 1
  const level = std.saturate(roughness) * d.f32(std.textureNumLevels(cube.$) - 1);
  return (
    std.textureSampleLevel(cube.$, smooth.$, turned(direction), level).rgb * settingsOf.$.intensity
  );
};

const NINE = Array.from({ length: 9 }, (_, k) => k);

/** Returns the nine spherical harmonic basis functions at the unit direction `n`. */
const basisOf = (n: d.v3f) => {
  'use gpu';
  return d.arrayOf(
    d.f32,
    9,
  )([
    0.282095,
    0.488603 * n.y,
    0.488603 * n.z,
    0.488603 * n.x,
    1.092548 * n.x * n.y,
    1.092548 * n.y * n.z,
    0.315392 * (3 * n.z * n.z - 1),
    1.092548 * n.x * n.z,
    0.546274 * (n.x * n.x - n.y * n.y),
  ]);
};

/**
 * Returns the light a white matte surface facing `normal` reflects, times `intensity`, from nine
 * spherical harmonics. A uniform environment of radiance L gives L.
 */
export const irradiance = (normal: d.v3f) => {
  'use gpu';
  const basis = basisOf(turned(normal));
  let light = d.vec3f();
  for (const k of tgpu.unroll(NINE)) light += harmonics.$[k].xyz * basis[k];
  return std.max(light, d.vec3f()) * settingsOf.$.intensity;
};

/**
 * Computes diffuse light and reflections from the environment, both darkened by the material's
 * `occlusion`. This is `sky.ambient`'s hook. Reflections look along `shading.reflectionOf`, scaled
 * by the lighting's `skyReflection`, and both shares go through `shading.surrounded`, as
 * `shading.hemisphere`'s do.
 */
export const ambient = (material: Material, point: Point) => {
  'use gpu';
  const toward = reflectionOf(point, material.roughness);
  return surrounded(
    material,
    point,
    irradiance(point.normal) * material.occlusion,
    reflection(toward, material.roughness) * lightSettings().skyReflection,
  );
};

/** Returns the environment in `direction` at `settings.blur`, as `sky.background()` draws it. */
export const backdrop = (direction: d.v3f) => {
  'use gpu';
  return reflection(direction, settingsOf.$.blur);
};

/**
 * Fogs by the lighting's `haze` in the colour of the environment behind each point, so what is far
 * melts into `backdrop`. Nearer air takes the light of a wider part of the sky, and below the
 * horizon it takes the horizon's. This is `sky.fog`'s hook.
 */
export const fog = (point: Point) => {
  'use gpu';
  const hidden = haze(point);
  const away = std.normalize(d.vec3f(-point.view.x, std.max(-point.view.y, 1e-3), -point.view.z));
  const air = reflection(away, std.mix(1, settingsOf.$.blur, hidden));
  return Air({ added: air * hidden, through: d.vec3f(1 - hidden) });
};

/** What `clip` returns: the clipped panorama and the strongest source it took, as a sun. */
export interface Clipped {
  /** Holds a copy of the panorama with no channel above the ceiling. */
  readonly image: HdrImage;
  /** Points towards the source in the panorama's frame, before `rotation`. */
  readonly direction: [number, number, number];
  /** Holds the source's linear colour, with its largest channel 1. */
  readonly color: [number, number, number];
  /** Holds the source's light as the lighting's `sunIntensity`, 0 when nothing was clipped. */
  readonly intensity: number;
}

const HALF_FLOAT_MAX = 65504;
const HALF_INFINITY = 0x7c00;
/** Clipped texels within this angle of a brighter one belong to its source. */
const SOURCE_COS = Math.cos((20 * Math.PI) / 180);

const fromHalf = (bits: number) => {
  const exponent = bits >> 10;
  const fraction = bits & 0x3ff;
  return exponent === 0 ? fraction * 2 ** -24 : (1 + fraction / 1024) * 2 ** (exponent - 15);
};

/** Returns the nearest half float's bits, for a value in the normal half-float range. */
const toHalf = (value: number) => {
  const exponent = Math.floor(Math.log2(value));
  // A fraction that rounds up to 1024 carries into the exponent
  return ((exponent + 15) << 10) + Math.round((value / 2 ** exponent - 1) * 1024);
};

/**
 * Lowers every channel of a panorama above `ceiling` to it, and returns the light it took from the
 * strongest source, such as a photographed sun, in the lighting's units. Give that back as the
 * lighting's sun: it then shadows, and the baked diffuse light doesn't ring. Clipped texels within
 * 20° of a brighter one count as one source. It runs on the CPU, in time proportional to the
 * pixels. Throws for a `ceiling` outside 2^-14 to 65 504.
 *
 * @param image a panorama in equirectangular projection, as `environment.add` reads it
 * @param ceiling the brightest a channel stays, in the panorama's linear units
 * @returns the clipped copy, and the strongest source's direction, colour and intensity
 */
export function clip(image: HdrImage, ceiling = 30): Clipped {
  if (!(ceiling >= 2 ** -14 && ceiling <= HALF_FLOAT_MAX)) {
    throw new RangeError(
      `environment.clip requires \`ceiling\` from 2^-14 to 65504. Received ${ceiling}.`,
    );
  }
  const { width, height } = image;
  const pixels = image.pixels.slice();
  const top = toHalf(ceiling);
  // Positive half floats order as their bits do
  const over = (bits: number) => bits > top && bits < 0x8000;
  // Each clipped texel's direction, and the light above the ceiling times its solid angle
  const taken: { direction: [number, number, number]; light: number[]; weight: number }[] = [];
  for (let y = 0; y < height; y++) {
    const latitude = (0.5 - (y + 0.5) / height) * PI;
    const angle = ((2 * PI) / width) * (PI / height) * Math.cos(latitude);
    for (let x = 0; x < width; x++) {
      const at = (y * width + x) * 4;
      const rgb = [pixels[at], pixels[at + 1], pixels[at + 2]];
      if (!over(rgb[0]) && !over(rgb[1]) && !over(rgb[2])) continue;
      const light = rgb.map((bits) =>
        over(bits) && bits < HALF_INFINITY ? (fromHalf(bits) - ceiling) * angle : 0,
      );
      for (let c = 0; c < 3; c++) if (over(rgb[c])) pixels[at + c] = top;
      const weight = light[0] + light[1] + light[2];
      if (weight === 0) continue;
      const around = ((x + 0.5) / width - 0.5) * 2 * PI;
      const ring = Math.cos(latitude);
      taken.push({
        direction: [ring * Math.cos(around), Math.sin(latitude), ring * Math.sin(around)],
        light,
        weight,
      });
    }
  }

  // Gather each texel into the source of the brightest texel near it
  taken.sort((a, b) => b.weight - a.weight);
  const sources: { seed: readonly number[]; members: typeof taken }[] = [];
  for (const texel of taken) {
    const [x, y, z] = texel.direction;
    const near = sources.find(({ seed }) => seed[0] * x + seed[1] * y + seed[2] * z > SOURCE_COS);
    if (near) near.members.push(texel);
    else sources.push({ seed: texel.direction, members: [texel] });
  }

  let best: Omit<Clipped, 'image'> = { direction: [0, 1, 0], color: [1, 1, 1], intensity: 0 };
  let most = 0;
  for (const { members } of sources) {
    const sum = [0, 0, 0];
    for (const { direction, weight } of members) {
      for (let i = 0; i < 3; i++) sum[i] += direction[i] * weight;
    }
    const length = Math.hypot(sum[0], sum[1], sum[2]);
    const direction: [number, number, number] = [sum[0] / length, sum[1] / length, sum[2] / length];
    // Irradiance facing the source; the lighting's units divide it by π
    const given = [0, 0, 0];
    for (const texel of members) {
      const [x, y, z] = texel.direction;
      const facing = Math.max(x * direction[0] + y * direction[1] + z * direction[2], 0);
      for (let c = 0; c < 3; c++) given[c] += (texel.light[c] * facing) / PI;
    }
    const total = given[0] + given[1] + given[2];
    if (total <= most) continue;
    most = total;
    const strongest = Math.max(given[0], given[1], given[2]);
    best = {
      direction,
      color: [given[0] / strongest, given[1] / strongest, given[2] / strongest],
      intensity: strongest,
    };
  }
  return { image: { width, height, pixels }, ...best };
}

/** Returns the unit direction through texel `uv` of cube face `face`, in WebGPU's layout. */
const faceDirection = (face: number, uv: d.v2f) => {
  'use gpu';
  const a = uv.x * 2 - 1;
  const b = uv.y * 2 - 1;
  let direction = d.vec3f(-a, -b, -1);
  if (face === 0) direction = d.vec3f(1, -b, -a);
  if (face === 1) direction = d.vec3f(-1, -b, a);
  if (face === 2) direction = d.vec3f(a, 1, b);
  if (face === 3) direction = d.vec3f(a, -1, -b);
  if (face === 4) direction = d.vec3f(a, -b, 1);
  return std.normalize(direction);
};

const SH_THREADS = 64;
/** Convolves each harmonic's band with the cosine lobe over π. */
const BANDS = [1, 2 / 3, 2 / 3, 2 / 3, 0.25, 0.25, 0.25, 0.25, 0.25];
const SH_SIDE = 32;

const halving = tgpu.bindGroupLayout({
  from: { texture: d.texture2dArray(d.f32) },
  into: { storageTexture: d.textureStorage2dArray('rgba16float', 'write-only') },
});
const prefiltering = tgpu.bindGroupLayout({
  into: { storageTexture: d.textureStorage2dArray('rgba16float', 'write-only') },
});

/** Returns a texel of a face `side` texels across times its solid angle, which alpha holds. */
const weighed = (texel: d.v2u, face: number, side: number) => {
  'use gpu';
  const ab = ((d.vec2f(texel) + 0.5) / side) * 2 - 1;
  const angle = 1 / std.pow(1 + std.dot(ab, ab), 1.5);
  return d.vec4f(std.textureLoad(halving.$.from, texel, face, 0).rgb * angle, angle);
};

// Texels near a face's centre span more of the sphere than those at its corners
const halve = /* @__PURE__ */ tgpu.computeFn({
  workgroupSize: [8, 8, 1],
  in: { gid: d.builtin.globalInvocationId },
})(({ gid }) => {
  'use gpu';
  const side = std.textureDimensions(halving.$.into);
  if (gid.x >= side.x || gid.y >= side.y) return;
  const at = gid.xy * 2;
  const from = d.f32(side.x * 2);
  const sum =
    weighed(at, gid.z, from) +
    weighed(at + d.vec2u(1, 0), gid.z, from) +
    weighed(at + d.vec2u(0, 1), gid.z, from) +
    weighed(at + d.vec2u(1, 1), gid.z, from);
  std.textureStore(halving.$.into, gid.xy, gid.z, d.vec4f(sum.xyz / sum.w, 1));
});

const panoramic = tgpu.bindGroupLayout({ source: { texture: d.texture2d(d.f32) } });
const cubic = tgpu.bindGroupLayout({ source: { texture: d.textureCube(d.f32) } });

const level = (l: number) => ({ baseMipLevel: l, mipLevelCount: 1 });
/** Workgroups of 8 along a side. */
const groups = (side: number) => Math.ceil(side / 8);
const UNTIMED = {};

/**
 * Creates an environment: a cube of radiance, a cube of reflections and nine spherical harmonics
 * of diffuse light, filled by `bake` from any source `add` prepared. Lit pipelines read it through
 * `sky.ambient` as the lighting's `ambient` hook; `sky.background()` draws it behind the scene.
 * Throws for a `size` that is not a power of two from 16 to 2048, or `samples` below 1.
 *
 * @injects definition the cube, the harmonics and the settings that `environment.reflection`,
 * `irradiance`, `backdrop`, `ambient` and `fog` read
 * @binds 1 uniform: `reflection` reads the settings, reflection cube and filtering sampler
 * @binds 2 uniform: `irradiance` and `ambient` read the settings and harmonics
 * @owns 2 textures, 2 buffers, a sampler, 3 pipelines plus one per texture kind used and one per added function, bind groups: the
 * radiance and reflection cubes, the settings and the harmonics; the kernels that read a panorama,
 * read a cube, halve the radiance, blur the reflections and sum the harmonics; a group per mip
 * level and per added texture. Both cubes hold the mirror level, since a dispatch can't sample a
 * texture it writes
 * @records `bake(frame, source)` when the source changes, before the passes that shade: one
 * compute pass with a dispatch per mip level of both cubes and one for the harmonics
 * @param options.size the side of each cube face, which sets memory and bake time
 * @returns an environment you bake and destroy
 */
export function create(root: TgpuRoot, options: Options = {}): Environment {
  const { size = 256, samples = 64 } = options;
  const levels = Math.log2(size);
  if (!Number.isInteger(levels) || size < 16 || size > 2048) {
    throw new RangeError(
      `environment.create requires \`size\` to be a power of two from 16 to 2048. Received ${size}.`,
    );
  }
  if (!Number.isInteger(samples) || samples < 1) {
    throw new RangeError(
      `environment.create requires \`samples\` to be an integer of at least 1. Received ${samples}.`,
    );
  }
  const radianceLevels = levels + 1;
  // The roughest level keeps 8 texels a side, or its reflections turn faceted
  const reflectionLevels = Math.min(6, levels - 2);
  const shLevel = Math.max(levels - Math.log2(SH_SIDE), 0);
  const shSide = size >> shLevel;

  const settings = root.createUniform(Settings, { ...defaults, ...options.settings });
  const cubeOf = (mipLevelCount: number) =>
    root
      .createTexture({ size: [size, size, 6], format: 'rgba16float', mipLevelCount })
      .$usage('sampled', 'storage');
  const radianceCube = cubeOf(radianceLevels);
  const reflectionCube = cubeOf(reflectionLevels);
  const shBuffer = root.createBuffer(Harmonics).$usage('uniform', 'storage');
  const sampler = root.createSampler({
    addressModeU: 'repeat',
    addressModeV: 'clamp-to-edge',
    addressModeW: 'clamp-to-edge',
    magFilter: 'linear',
    minFilter: 'linear',
    mipmapFilter: 'linear',
  });

  const storageAt = (texture: typeof radianceCube, l: number) =>
    texture.createView(d.textureStorage2dArray('rgba16float', 'write-only'), level(l));
  const radianceTop = storageAt(radianceCube, 0);
  const mirror = storageAt(reflectionCube, 0);
  const radianceView = radianceCube.createView(d.textureCube(d.f32));
  const reflectionView = reflectionCube.createView(d.textureCube(d.f32));
  const shView = radianceCube.createView(d.texture2dArray(d.f32), level(shLevel));
  const shOut = shBuffer.as('mutable');
  const shIn = shBuffer.as('uniform');

  const halvings = Array.from({ length: radianceLevels - 1 }, (_, i) => ({
    side: size >> (i + 1),
    group: root.createBindGroup(halving, {
      from: radianceCube.createView(d.texture2dArray(d.f32), level(i)),
      into: storageAt(radianceCube, i + 1),
    }),
  }));
  const blurs = Array.from({ length: reflectionLevels - 1 }, (_, i) => ({
    side: size >> (i + 1),
    group: root.createBindGroup(prefiltering, { into: storageAt(reflectionCube, i + 1) }),
  }));

  // The solid angle of one texel of the top radiance level, for filtered importance sampling
  const texelAngle = (4 * PI) / (6 * size * size);
  const lastLevel = reflectionLevels - 1;
  const prefilter = tgpu.computeFn({
    workgroupSize: [8, 8, 1],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const side = std.textureDimensions(prefiltering.$.into);
    if (gid.x >= side.x || gid.y >= side.y) return;
    const n = faceDirection(gid.z, (d.vec2f(gid.xy) + 0.5) / d.f32(side.x));
    const roughness = std.log2(size / d.f32(side.x)) / lastLevel;
    const alpha = roughness * roughness;
    const alpha2 = alpha * alpha;
    const pole = std.select(d.vec3f(0, 1, 0), d.vec3f(1, 0, 0), std.abs(n.y) > 0.999);
    const tangent = std.normalize(std.cross(pole, n));
    const bitangent = std.cross(n, tangent);

    let sum = d.vec3f();
    let weight = d.f32(0);
    for (let i = d.u32(0); i < samples; i++) {
      // Hammersley points: even steps around, the bit-reversed index up
      const around = (d.f32(i) / samples) * (2 * PI);
      const up = d.f32(std.reverseBits(i)) * 2.3283064365386963e-10;
      const cosTheta = std.sqrt((1 - up) / (1 + (alpha2 - 1) * up));
      const sinTheta = std.sqrt(1 - cosTheta * cosTheta);
      const h =
        tangent * (sinTheta * std.cos(around)) +
        bitangent * (sinTheta * std.sin(around)) +
        n * cosTheta;
      const l = h * (2 * cosTheta) - n;
      const nl = std.dot(n, l);
      if (nl > 0) {
        const spread = (cosTheta * alpha2 - cosTheta) * cosTheta + 1;
        const density = alpha2 / (PI * spread * spread);
        // Read a level whose texels cover the sample's share of the lobe
        const share = 4 / (samples * density);
        const lod = std.max(0.5 * std.log2(share / texelAngle) + 1, 0);
        sum += std.textureSampleLevel(radianceView.$, sampler.$, l, lod).rgb * nl;
        weight += nl;
      }
    }
    std.textureStore(prefiltering.$.into, gid.xy, gid.z, d.vec4f(sum / std.max(weight, 1e-4), 1));
  });

  const summed = workgroup.reduce(workgroup.sum(Harmonics), SH_THREADS);
  const texels = 6 * shSide * shSide;
  const project = tgpu.computeFn({
    workgroupSize: [SH_THREADS],
    in: { lid: d.builtin.localInvocationIndex },
  })(({ lid }) => {
    'use gpu';
    // The solid angle each texel covers adds up in the first harmonic's alpha
    const sums = Harmonics();
    for (let t = d.u32(lid); t < texels; t += SH_THREADS) {
      const face = std.intdiv(t, d.u32(shSide * shSide));
      const x = t % shSide;
      const y = std.intdiv(t, d.u32(shSide)) % shSide;
      const uv = (d.vec2f(d.f32(x), d.f32(y)) + 0.5) / shSide;
      const ab = uv * 2 - 1;
      // A texel's solid angle on a cube face of half-width 1
      const angle = 4 / (shSide * shSide * std.pow(1 + std.dot(ab, ab), 1.5));
      const n = faceDirection(face, uv);
      const c = std.textureLoad(shView.$, d.vec2u(x, y), face, 0).rgb * angle;
      const basis = basisOf(n);
      for (const k of tgpu.unroll(NINE)) sums[k] = sums[k] + d.vec4f(c * basis[k], 0);
      sums[0].w += angle;
    }
    const total = summed(sums, lid);
    if (lid === 0) {
      // Scale the summed solid angle to the sphere's, then convolve with the cosine lobe over π
      const whole = (4 * PI) / total[0].w;
      for (const k of tgpu.unroll(NINE)) {
        shOut.$[k] = d.vec4f(total[k].xyz * (whole * BANDS[k]), 0);
      }
    }
  });

  const halvingPipeline = root.createComputePipeline({ compute: halve });
  const prefilterPipeline = root.createComputePipeline({ compute: prefilter });
  const projectPipeline = root.createComputePipeline({ compute: project });

  const projected = (lightFrom: skies.LightFrom) =>
    root.createComputePipeline({
      compute: tgpu.computeFn({
        workgroupSize: [8, 8, 1],
        in: { gid: d.builtin.globalInvocationId },
      })(({ gid }) => {
        'use gpu';
        if (gid.x >= size || gid.y >= size) return;
        const direction = faceDirection(gid.z, (d.vec2f(gid.xy) + 0.5) / size);
        const light = std.clamp(lightFrom(direction), d.vec3f(), d.vec3f(HALF_FLOAT_MAX));
        std.textureStore(radianceTop.$, gid.xy, gid.z, d.vec4f(light, 1));
        std.textureStore(mirror.$, gid.xy, gid.z, d.vec4f(light, 1));
      }),
    });

  // A panorama texel spans 2π / width and a face texel about π / (2 size)
  const fromPanorama = (direction: d.v3f) => {
    'use gpu';
    const width = d.f32(std.textureDimensions(panoramic.$.source).x);
    const lod = std.max(std.log2(width / (4 * size)), 0);
    const u = std.atan2(direction.z, direction.x) / (2 * PI) + 0.5;
    const v = 0.5 - std.asin(std.clamp(direction.y, -1, 1)) / PI;
    return std.textureSampleLevel(panoramic.$.source, sampler.$, d.vec2f(u, v), lod).rgb;
  };
  const fromCube = (direction: d.v3f) => {
    'use gpu';
    const width = d.f32(std.textureDimensions(cubic.$.source).x);
    const lod = std.max(std.log2(width / size), 0);
    return std.textureSampleLevel(cubic.$.source, sampler.$, direction, lod).rgb;
  };
  let panoramaPipeline: TgpuComputePipeline | undefined;
  let cubePipeline: TgpuComputePipeline | undefined;

  const prepared = new WeakMap<
    Prepared,
    () => { pipeline: TgpuComputePipeline; group?: TgpuBindGroup }
  >();
  const kernels: TgpuComputePipeline[] = [halvingPipeline, prefilterPipeline, projectPipeline];

  const prepare = (source: skies.LightFrom) => {
    const pipeline = projected(source);
    kernels.push(pipeline);
    return pipeline;
  };

  const bindTexture = (texture: FloatTexture) => {
    const [, , layers = 1] = texture.props.size;
    if (layers === 6) {
      const faces = texture.createView(d.textureCube(d.f32));
      return {
        pipeline: (cubePipeline ??= prepare(fromCube)),
        group: root.createBindGroup(cubic, { source: faces }),
      };
    }
    if (layers !== 1) {
      throw new RangeError(
        `An environment reads a 2D panorama or a cube of 6 layers. Received ${layers} layers.`,
      );
    }
    const panorama = texture.createView(d.texture2d(d.f32));
    return {
      pipeline: (panoramaPipeline ??= prepare(fromPanorama)),
      group: root.createBindGroup(panoramic, { source: panorama }),
    };
  };

  const inject: Inject = (cfg) =>
    cfg
      .with(settingsOf, () => settings.$)
      .with(harmonics, () => shIn.$)
      .with(cube, () => reflectionView.$)
      .with(smooth, () => sampler.$);

  const destroy = () => {
    radianceCube.destroy();
    reflectionCube.destroy();
    shBuffer.destroy();
  };

  return {
    settings,
    radiance: radianceCube,
    reflections: reflectionCube,
    reflection: tgpu.fn(reflection).pipe(inject),
    irradiance: tgpu.fn(irradiance).pipe(inject),
    ambient: tgpu.fn(ambient).pipe(inject),
    fog: tgpu.fn(fog).pipe(inject),

    add(source) {
      const handle: Prepared = { '~prepared': true };
      if (typeof source === 'function') {
        const entry = { pipeline: prepare(source) };
        prepared.set(handle, () => entry);
        return handle;
      }
      if (isTexture(source)) {
        const entry = bindTexture(source);
        prepared.set(handle, () => entry);
        return handle;
      }
      if (source && typeof source === 'object' && 'output' in source) {
        const spec = 'spec' in source ? (source as { spec?: { layers?: number } }).spec : undefined;
        if (spec?.layers === 6) cubePipeline ??= prepare(fromCube);
        else panoramaPipeline ??= prepare(fromPanorama);
        const bound = memo((texture: FloatTexture) => bindTexture(texture));
        prepared.set(handle, () => bound(source.output));
        return handle;
      }
      throw new TypeError(
        'environment.add expects a texture, a texture handle with `output`, or a GPU function.',
      );
    },

    bake(target, source, timed) {
      const resolve = prepared.get(source);
      if (!resolve) {
        throw new Error('Call `add` on this environment before passing its source to `bake`.');
      }
      const found = resolve();
      const pass = encoderOf(target).beginComputePass(timed ?? UNTIMED);
      pass.setPipeline(found.pipeline);
      if (found.group) pass.setBindGroup(found.group);
      pass.dispatchWorkgroups(groups(size), groups(size), 6);
      pass.setPipeline(halvingPipeline);
      for (const { side, group } of halvings) {
        pass.setBindGroup(group);
        pass.dispatchWorkgroups(groups(side), groups(side), 6);
      }
      pass.setPipeline(prefilterPipeline);
      for (const { side, group } of blurs) {
        pass.setBindGroup(group);
        pass.dispatchWorkgroups(groups(side), groups(side), 6);
      }
      pass.setPipeline(projectPipeline);
      pass.dispatchWorkgroups(1);
      pass.end();
    },

    background: (given) => skies.background(tgpu.fn(backdrop).pipe(inject), given),

    inject: () => inject,

    initAsync: (compile = pipelines.compile) => compile(kernels),

    destroy,
    [Symbol.dispose]: destroy,
  };
}
