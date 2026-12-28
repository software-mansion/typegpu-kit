import * as pipelines from '../pipelines.ts';
import { memo } from '../memo.ts';
import { type RenderedInput, type SizeSource } from '../targets.ts';
import { linearToSrgb, srgbToLinear } from '@typegpu/color';
import {
  d,
  std,
  tgpu,
  type TgpuCommandEncoder,
  type TgpuFragmentFn,
  type TgpuRenderCommands,
  type TgpuRoot,
  type TgpuUniform,
} from 'typegpu';
import { dtOf, onSettle, encoderOf, type Frame } from '../frames.ts';
import type * as profiler from '../profiler.ts';
import * as bindings from '../bindings.ts';
import { unfilled, type Inject } from '../inject.ts';
import * as workgroup from '../workgroup.ts';
import {
  effect,
  filtering,
  fitRegion,
  sample,
  sourceOf,
  texel,
  within,
  type Destination,
  type Effect,
  type FloatTexture,
  type Pixel,
  type RecordOptions,
  type Rendered,
} from './post.ts';

import { luminance, dither, neutral, type Tone } from './tone.ts';

export const Settings = /* @__PURE__ */ d.struct({
  /** Multiplies the source before tone mapping. */
  exposure: d.f32,
  /**
   * Sets corner darkening from 0 for none, the default, to 1 for full darkening. With
   * premultiplied alpha, corners fade out.
   */
  vignette: d.f32,
  /** Sets dither amplitude in 8-bit steps of the stored output. A value of 0 disables it. */
  dither: d.f32,
  /** Scales the glow from `options.glow` added to the source. */
  glowIntensity: d.f32,
});

export const defaults: d.Infer<typeof Settings> = {
  exposure: 1,
  vignette: 0,
  dither: 1,
  glowIntensity: 0.12,
};

/**
 * This type selects source filtering. `linear` interpolates texels. `sharp` keeps texels square
 * and blends one-pixel seams, so fractional pixel-art scaling avoids uneven texel widths and
 * scrolling shimmer.
 */
export type Filter = 'linear' | 'sharp';

export interface Options {
  /** Sets the output format, such as the canvas format. */
  readonly format: GPUTextureFormat;
  /**
   * Provides the current picture through its output and optional region.
   */
  readonly source: Rendered;
  /**
   * Selects the source region from its top-left corner, such as `screen.hdr.region` when drawing below
   * full resolution. `draw` reads it on every call. Default the region of a rendered `source`,
   * else the whole texture.
   */
  readonly region?: SizeSource;
  /**
   * Adds a bloom, or a glow of your own such as an emission target, before tone mapping. `draw`
   * reads its `output` and `region` on every call. Default none.
   */
  readonly glow?: Rendered | null;
  /**
   * Transforms the filtered source before glow, exposure and tone mapping. Default no change.
   * @gpu
   */
  readonly beforeTone?: Pixel;
  /** Supplies resources read by the shader callbacks. Default none. */
  readonly shared?: readonly bindings.Shareable[] | bindings.Shared;
  /**
   * Multiplies `settings.exposure` by an exposure adapted to the picture on the GPU, such as one
   * from `finish.exposure` recorded before this pass. Default none.
   */
  readonly exposure?: Pick<Exposure, 'inject'>;
  /**
   * Maps linear source colours to display range with `aces`, `neutral`, `reinhard`, `agx` or a
   * custom curve. Use `null` for sources already in display range. Default `neutral`.
   * @gpu
   */
  readonly tone?: Tone | null;
  /**
   * Selects `linear` filtering or `sharp` filtering for fractionally scaled pixel art. `sharp`
   * keeps texels square and blends seams. Default `linear`.
   */
  readonly filter?: Filter;
  /**
   * Applies the sRGB transfer function in the shader. Use false for encoded colours, such as
   * pixel art painted in screen colours. Formats ending in `-srgb` encode on storage. Default
   * true unless `format` ends in `-srgb`.
   */
  readonly encode?: boolean;
  /**
   * Grades or tints the colour after tone mapping and before the vignette, encoding and dither.
   * It receives the colour and output UV coordinates from 0 to 1. Read other pixels with
   * `finish.picture(uv)` and glow with `finish.glow(uv)`. Default none.
   * @gpu
   */
  readonly grade?: (color: d.v3f, uv: d.v2f) => d.v3f;
  /**
   * Selects output alpha handling. `premultiplied` requires premultiplied source colour,
   * preserves alpha and raises it where glow adds light. The output remains premultiplied so a
   * surface can show its background. Default `opaque`, which writes alpha 1.
   */
  readonly alpha?: 'opaque' | 'premultiplied';
  /**
   * Sets initial values over `defaults`. Default `defaults`, with exposure 1, vignette 0,
   * dither 1 and glowIntensity 0.12.
   */
  readonly settings?: Partial<d.InferInput<typeof Settings>>;
}

/** @hidden */
type GlowInput<T> = T extends null | undefined ? T : RenderedInput<T>;

/**
 * The final pass handle returned by `finish.create`. It owns no large GPU buffers or targets and
 * needs no `destroy()`. (By contrast, `finish.exposure` returns a disposable `Exposure`.)
 */
export interface Finish extends Effect {
  /**
   * Holds `defaults` with overrides from `settings`. Use `patch` to upload only the fields you
   * supply.
   */
  readonly settings: TgpuUniform<typeof Settings>;
  /** Draws into the caller's pass, which usually targets the canvas. */
  draw(pass: TgpuRenderCommands): void;
  /**
   * Records a pass of its own into a view, such as `surface.view(frame)`, or a target's region. A
   * `viewport` draws the picture into that rectangle and clears the rest, transparent with
   * `alpha: 'premultiplied'` and black otherwise. Optional timer writes measure the pass.
   */
  record(target: Frame | TgpuCommandEncoder, into: Destination, options?: RecordOptions): void;
}

const sourceLayout = /* @__PURE__ */ tgpu.bindGroupLayout({
  source: { texture: d.texture2d(d.f32) },
});
const glowLayout = /* @__PURE__ */ bindings.layout({ glow: { texture: d.texture2d(d.f32) } });

const outside = (): never => {
  throw new Error(
    'Call `finish.picture` and `finish.glow` only from the `grade` callback of `finish.create`.',
  );
};
const shadeOf = /* @__PURE__ */ tgpu.slot<(uv: d.v2f) => d.v4f>(outside);
const glowOf = /* @__PURE__ */ tgpu.slot<(uv: d.v2f) => d.v3f>(outside);

/** Moves a place between texels to the nearest one's centre, but for a pixel's blend at seams. */
const squared = (uv: d.v2f) => {
  'use gpu';
  const at = uv / texel();
  const seam = std.floor(at + 0.5);
  return (seam + std.clamp((at - seam) / std.fwidth(at), d.vec2f(-0.5), d.vec2f(0.5))) * texel();
};

/**
 * Samples glow at output UV coordinates from 0 to 1. It returns linear colour before applying
 * `glowIntensity`, or zero without glow. Call this only from the final pass `grade` function.
 */
export const glow = (uv: d.v2f) => {
  'use gpu';
  return glowOf.$(uv);
};

/**
 * Samples the source with glow, exposure and tone mapping at output UV coordinates from 0 to 1.
 * This is the colour passed to `grade`. Call it only from the final pass `grade` function.
 */
export const picture = (uv: d.v2f) => {
  'use gpu';
  return shadeOf.$(uv).xyz;
};

/**
 * Creates the final pass of a frame. It reads the source, adds glow, tone maps, grades, applies
 * the vignette, encodes and dithers. It draws one triangle into the caller pass.
 *
 * @allocates on first use and change: bind groups for new source, glow or shared resources
 * @owns 2 or 3 buffers, a sampler, a pipeline, bind groups, a shared group from `post` with parts:
 * the final pass keeps settings and regions, and binds the source and optional glow.
 * Exposure keeps settings, timing and the adapted value, and binds the source.
 * @records Record exposure after drawing its source. After bloom and exposure, draw the
 * final triangle in your pass or record it in a pass of its own.
 * @param options.source the rendered picture, read at every `draw`
 * @param options.region the part of the source that holds the picture, read at every `draw`
 * @param options.glow a bloom, or a glow of your own, added before tone mapping
 * @param options.exposure an adapted exposure, read on the GPU
 * @returns a final pass you draw every frame
 */
export function create<S, G = undefined>(
  root: TgpuRoot,
  options: {
    readonly [K in keyof Options]: K extends 'source'
      ? S & RenderedInput<S>
      : K extends 'glow'
        ? G & GlowInput<G>
        : Options[K];
  },
): Finish;
export function create(root: TgpuRoot, options: Options): Finish {
  const { format, tone = neutral, filter = 'linear', grade, beforeTone } = options;
  const { exposure: adapted, glow: glowSource } = options;
  const added = glowSource == null ? undefined : sourceOf({ source: glowSource });
  const light = added && glowLayout.bind({ glow: added });
  const srgbOutput = format.endsWith('-srgb');
  const encode = options.encode ?? !srgbOutput;
  const sharp = filter === 'sharp';
  const covered = options.alpha === 'premultiplied';

  const settings = root.createUniform(Settings, { ...defaults, ...options.settings });
  const glowRegion = root.createUniform(d.vec2f);

  const glowAt = (uv: d.v2f) => {
    'use gpu';
    if (light === undefined) return d.vec3f();
    const size = d.vec2f(std.textureDimensions(light.$.glow));
    const at = within((uv * glowRegion.$) / size, glowRegion.$, size);
    return std.textureSampleLevel(light.$.glow, filtering.$, at, 0).xyz;
  };

  const shade = (uv: d.v2f) => {
    'use gpu';
    let read = d.vec4f();
    if (sharp) read = sample(squared(uv));
    else read = sample(uv);
    if (beforeTone !== undefined) read = beforeTone(read, uv);
    let color = read.xyz;
    let coverage = d.f32(1);
    if (covered) coverage = std.saturate(read.w);

    if (light !== undefined) {
      const lit = glowAt(uv) * settings.$.glowIntensity;
      color += lit;
      if (covered) coverage = std.saturate(coverage + std.max(lit.x, std.max(lit.y, lit.z)));
    }

    // Unpremultiply colour before tone mapping and grading
    if (covered) color = color / std.max(coverage, 0.0001);
    color = color * settings.$.exposure;
    if (adapted !== undefined) color = color * current.$;
    if (tone !== null) color = tone(color);
    return d.vec4f(color, coverage);
  };

  const fragment = tgpu.fragmentFn({
    in: { position: d.builtin.position, uv: d.vec2f },
    out: d.vec4f,
  })(({ position, uv }) => {
    'use gpu';
    const shaded = shade(uv);
    let coverage = shaded.w;
    let color = shaded.xyz;
    if (grade !== undefined) color = grade(color, uv);

    const edge = uv - 0.5;
    const fade = std.saturate(1 - std.dot(edge, edge) * 2 * settings.$.vignette);
    if (covered) coverage = coverage * fade;
    else color = color * fade;
    if (encode) color = linearToSrgb(color);

    // Apply noise in encoded colour space. An -srgb output encodes during storage, so decode
    // before writing. Scale noise by coverage to keep transparent pixels clear
    const steps = settings.$.dither;
    if (srgbOutput)
      color = srgbToLinear(dither(linearToSrgb(color), position.xy, steps) * coverage);
    else color = dither(color, position.xy, steps) * coverage;

    return d.vec4f(color, coverage);
  });

  const written: [number, number] = [0, 0];
  const pass = effect(root, {
    source: sourceOf(options),
    format,
    fragment: fragment as TgpuFragmentFn<{ uv: d.Vec2f }, d.Vec4f>,
    label: 'finish',
    clear: covered ? [0, 0, 0, 0] : [0, 0, 0, 1],
    ...(options.shared && { shared: options.shared }),
    ...(light && { parts: [light] }),
    fill: (cfg) =>
      (adapted ? cfg.pipe(adapted.inject()) : cfg).with(shadeOf, shade).with(glowOf, glowAt),
    prepare() {
      if (added && fitRegion(written, added.output, added.region)) glowRegion.write(written);
    },
  });
  return { settings, ...pass };
}

export const ExposureSettings = /* @__PURE__ */ d.struct({
  /**
   * Sets the average luminance the exposed picture aims for, as a geometric mean over the picture.
   * Must be above 0.
   */
  key: d.f32,
  /** Sets the lowest exposure, for the brightest pictures. Must be above 0. */
  lowest: d.f32,
  /** Sets the highest exposure, for the darkest pictures. Must be at least `lowest`. */
  highest: d.f32,
  /**
   * Sets how fast exposure rises after the picture darkens, per second. Each second closes
   * `1 - e^-rise` of the remaining stops.
   */
  rise: d.f32,
  /** Sets how fast exposure falls after the picture brightens, per second, as `rise` does. */
  fall: d.f32,
});

export const exposureDefaults: d.Infer<typeof ExposureSettings> = {
  key: 0.18,
  lowest: 1 / 16,
  highest: 16,
  rise: 1,
  fall: 3,
};

/**
 * Provides the adapted exposure in shaders created from `root.pipe(eye.inject())`, the multiplier
 * a final pass with `exposure: eye` applies before its tone curve.
 */
export const current = /* @__PURE__ */ tgpu.accessor(
  d.f32,
  /* @__PURE__ */ unfilled('`finish.current`', 'eye', 'a `finish.exposure`'),
);

export interface ExposureOptions {
  /**
   * Provides the current picture through its output and optional region.
   */
  readonly source: Rendered;
  /**
   * Selects the source region from its top-left corner, such as `screen.hdr.region` when drawing below
   * full resolution. `record` reads it on every call. Default the region of a rendered `source`,
   * else the whole texture.
   */
  readonly region?: SizeSource;
  /**
   * Sets initial values over `exposureDefaults`. Default `exposureDefaults`, with key 0.18, lowest 1/16, highest
   * 16, rise 1 and fall 3.
   */
  readonly settings?: Partial<d.InferInput<typeof ExposureSettings>>;
}

export interface Exposure extends Disposable {
  /**
   * Holds `exposureDefaults` with overrides from `settings`. Use `patch` to upload only the fields you
   * supply.
   */
  readonly settings: TgpuUniform<typeof ExposureSettings>;
  /** Fills `finish.current` with the adapted exposure. */
  inject(): Inject;
  /** Compiles the measuring pipeline. Calling it is optional. */
  initAsync(compile?: pipelines.Compile): Promise<void>;
  /**
   * Measures the source and moves the exposure towards its target by `dt` seconds of adaptation,
   * the frame's `dt` by default. Record it after whatever wrote the source and before the final
   * pass. The first `record`, the first after `reset`, and one given an encoder without `dt`
   * take the target at once. Optional timer writes measure the pass.
   */
  record(target: Frame | TgpuCommandEncoder, options?: ExposureRecordOptions): void;
  /** Takes the target at once at the next `record`, for example after a camera cut. */
  reset(): void;
  /** Destroys the exposure buffer. */
  destroy(): void;
}

export interface ExposureRecordOptions extends profiler.Timed {
  /** Sets the seconds of adaptation. Default the frame's `dt`, or the target at once. */
  readonly dt?: number;
}

/** Samples on a GRID × GRID lattice over the region, shared by one workgroup's threads. */
const GRID = 64;
const THREADS = 256;
/** Counts darker pixels as this luminance, so black areas do not drive exposure to infinity. */
const DARKEST = 1e-4;

const Step = /* @__PURE__ */ d.struct({ region: d.vec2f, dt: d.f32, reset: d.u32 });

/**
 * Creates an exposure that adapts to the picture on the GPU. Each `record`
 * averages the log luminance of 4096 filtered samples over the source in one workgroup. It then
 * eases the exposure towards `key` divided by that average, within `lowest` and `highest`. The
 * exposure stays in a GPU buffer, and nothing is read back.
 *
 * @injects member `finish.current`, for the final pass or shaders of your own
 * @binds 1 storage: `finish.current`, read-only
 * @param options.source the linear picture, read at every `record`
 * @param options.region the part of the source that holds the picture, read at every `record`
 * @returns an exposure you record every frame and destroy
 */
export function exposure<S>(
  root: TgpuRoot,
  options: {
    readonly [K in keyof ExposureOptions]: K extends 'source'
      ? S & RenderedInput<S>
      : ExposureOptions[K];
  },
): Exposure;
export function exposure(root: TgpuRoot, options: ExposureOptions): Exposure {
  const source = sourceOf(options);
  const initial = { ...exposureDefaults, ...options.settings };
  if (!(initial.key > 0 && initial.lowest > 0 && initial.highest >= initial.lowest)) {
    throw new RangeError(
      `Exposure requires \`settings.key\` and \`settings.lowest\` above 0, and \`settings.highest\` at least as high as \`settings.lowest\`. Got key ${initial.key}, lowest ${initial.lowest} and highest ${initial.highest}.`,
    );
  }

  const settings = root.createUniform(ExposureSettings, initial);
  const pace = root.createUniform(Step);
  // 0 until the first record, which then takes the target at once
  const state = root.createBuffer(d.f32, 0).$usage('storage');
  const adapted = state.as('mutable');
  const readable = state.as('readonly');
  const sampler = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const summed = workgroup.reduce(workgroup.sum(d.f32), THREADS);

  const meter = tgpu.computeFn({
    workgroupSize: [THREADS],
    in: { lid: d.builtin.localInvocationIndex },
  })(({ lid }) => {
    'use gpu';
    const size = d.vec2f(std.textureDimensions(sourceLayout.$.source));
    const spacing = pace.$.region / size / GRID;

    // Each sample sits between texels, so linear filtering averages four of them. The last ones
    // stay on the centres of the region's edge texels, so filtering reads nothing beyond it
    let sum = d.f32(0);
    for (let i = d.u32(lid); i < GRID * GRID; i += THREADS) {
      const cell = d.vec2f(d.f32(i % GRID), d.f32(std.intdiv(i, d.u32(GRID))));
      const at = within((cell + 0.5) * spacing, pace.$.region, size);
      const color = std.textureSampleLevel(sourceLayout.$.source, sampler.$, at, 0).xyz;
      sum += std.log2(std.max(luminance(color), DARKEST));
    }
    const total = summed(sum, lid);

    if (lid === 0) {
      // Work in stops, so rising and falling ease evenly at any brightness
      const average = total / (GRID * GRID);
      const target = std.clamp(
        std.log2(settings.$.key) - average,
        std.log2(settings.$.lowest),
        std.log2(settings.$.highest),
      );

      let next = target;
      const was = adapted.$;
      if (was > 0 && pace.$.reset === 0) {
        const from = std.log2(was);
        const rate = std.select(settings.$.fall, settings.$.rise, target > from);
        next = from + (target - from) * (1 - std.exp(-pace.$.dt * rate));
      }
      adapted.$ = std.exp2(next);
    }
  });

  const pipeline = root.createComputePipeline({ compute: meter }).$name('exposure');
  const sourceGroup = memo((texture: FloatTexture) =>
    root.createBindGroup(sourceLayout, { source: texture }),
  );

  const stepped = { region: [0, 0] as [number, number], dt: 0, reset: 0 };
  let reset = false;
  const described: { timestampWrites?: profiler.Timed['timestampWrites'] } = {};

  const destroy = () => state.destroy();

  return {
    settings,

    inject: () => (cfg) => cfg.with(current, readable),

    initAsync: (compile = pipelines.compile) => compile([pipeline]),

    record(target, recording) {
      const texture = source.output;
      fitRegion(stepped.region, texture, source.region);
      stepped.dt = dtOf(target, recording?.dt);
      stepped.reset = reset ? 1 : 0;
      pace.write(stepped);

      described.timestampWrites = recording?.timestampWrites;
      const pass = encoderOf(target).beginComputePass(described);
      pass.setPipeline(pipeline);
      pass.setBindGroup(sourceGroup(texture));
      pass.dispatchWorkgroups(1);
      pass.end();
      if (reset) {
        reset = false;
        onSettle(target, (outcome) => {
          if (outcome === 'discarded') reset = true;
        });
      }
    },

    reset() {
      reset = true;
    },

    destroy,
    [Symbol.dispose]: destroy,
  };
}
