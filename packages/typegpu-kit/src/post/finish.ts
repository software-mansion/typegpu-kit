import * as pipelines from '../pipelines.ts';
import { memo, passInto } from '../memo.ts';
import { type RenderedInput, type SizeSource } from '../targets.ts';
import { linearToSrgb, srgbToLinear } from '@typegpu/color';
import {
  common,
  d,
  std,
  tgpu,
  type TgpuCommandEncoder,
  type TgpuRenderCommands,
  type TgpuRoot,
  type TgpuUniform,
} from 'typegpu';
import { dtOf, onSettle, encoderOf, type Frame } from '../frames.ts';
import type * as profiler from '../profiler.ts';
import type * as bindings from '../bindings.ts';
import { unfilled, type Inject } from '../inject.ts';
import * as workgroup from '../workgroup.ts';
import {
  fitRegion,
  within,
  type FloatTexture,
  type Rendered,
  type Pixel,
  sourceOf,
  sharedOf,
} from './post.ts';

import { luminance, dither, neutral, type Tone } from './tone.ts';

export const Settings = /* @__PURE__ */ d.struct({
  /** Multiplies the source before tone mapping. */
  exposure: d.f32,
  /**
   * Sets corner darkening from 0 for none to 1 for full darkening. With premultiplied alpha,
   * corners fade out.
   */
  vignette: d.f32,
  /** Sets dither amplitude in 8-bit steps of the stored output. A value of 0 disables it. */
  dither: d.f32,
  /** Scales the glow from `options.glow` added to the source. */
  glowIntensity: d.f32,
});

export const defaults: d.Infer<typeof Settings> = {
  exposure: 1,
  vignette: 0.35,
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
   * Maps linear source colours to display range with `aces`, `neutral`, `reinhard` or a custom
   * curve. Use `null` for sources already in display range. Default `neutral`.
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
   * Sets initial values over `defaults`. Default `defaults`, with exposure 1, vignette 0.35,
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
export interface Finish {
  /**
   * Holds `defaults` with overrides from `settings`. Use `patch` to upload only the fields you
   * supply.
   */
  readonly settings: TgpuUniform<typeof Settings>;
  /** Compiles the pipeline. Calling it is optional. */
  initAsync(compile?: pipelines.Compile): Promise<void>;
  /** Draws into the caller's pass, which usually targets the canvas. */
  draw(pass: TgpuRenderCommands): void;
  /**
   * Opens a pass on `view`, such as `surface.view(frame)`, draws into it and ends it. A
   * `viewport` draws the picture into that rectangle and clears the rest, transparent with
   * `alpha: 'premultiplied'` and black otherwise. Optional timer writes measure the pass.
   */
  record(target: Frame | TgpuCommandEncoder, view: GPUTextureView, options?: RecordOptions): void;
}

/** A rectangle of the output in pixels, from its top-left corner. */
export interface Viewport {
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
}

export interface RecordOptions extends profiler.Timed {
  /** Draws into this rectangle of the view, such as a letterbox. Default the whole view. */
  readonly viewport?: Viewport;
}

const sourceLayout = /* @__PURE__ */ tgpu.bindGroupLayout({
  source: { texture: d.texture2d(d.f32) },
});
const glowLayout = /* @__PURE__ */ tgpu.bindGroupLayout({
  glow: { texture: d.texture2d(d.f32) },
});

const Regions = /* @__PURE__ */ d.struct({ source: d.vec2f, glow: d.vec2f });

const outside = (): never => {
  throw new Error(
    'Call `finish.picture` and `finish.glow` only from the `grade` callback of `finish.create`.',
  );
};
const settingsOf = /* @__PURE__ */ tgpu.accessor(Settings, outside);
const regionsOf = /* @__PURE__ */ tgpu.accessor(Regions, outside);
const samplerOf = /* @__PURE__ */ tgpu.accessor(d.sampler(), outside);
const sharp = /* @__PURE__ */ tgpu.slot(false);
const glowing = /* @__PURE__ */ tgpu.slot(false);
const adapting = /* @__PURE__ */ tgpu.slot(false);
const premultiplied = /* @__PURE__ */ tgpu.slot(false);
const before = /* @__PURE__ */ tgpu.slot<Pixel | null>(null);
const toneOf = /* @__PURE__ */ tgpu.slot<Tone | null>(neutral);

const sourceAt = (uv: d.v2f) => {
  'use gpu';
  const part = regionsOf.$.source;
  const size = d.vec2f(std.textureDimensions(sourceLayout.$.source));

  let at = (uv * part) / size;
  if (sharp.$) {
    const texel = uv * part;
    const seam = std.floor(texel + 0.5);
    const blend = std.clamp((texel - seam) / std.fwidth(texel), d.vec2f(-0.5), d.vec2f(0.5));
    at = (seam + blend) / size;
  }

  return std.textureSampleLevel(sourceLayout.$.source, samplerOf.$, within(at, part, size), 0);
};

/**
 * Samples glow at output UV coordinates from 0 to 1. It returns linear colour before applying
 * `glowIntensity`, or zero without glow. Call this only from the final pass `grade` function.
 */
export const glow = (uv: d.v2f) => {
  'use gpu';
  const part = regionsOf.$.glow;
  if (!glowing.$) return d.vec3f();

  const size = d.vec2f(std.textureDimensions(glowLayout.$.glow));
  const at = within((uv * part) / size, part, size);
  return std.textureSampleLevel(glowLayout.$.glow, samplerOf.$, at, 0).xyz;
};

const shade = (uv: d.v2f) => {
  'use gpu';
  let read = sourceAt(uv);
  if (before.$ !== null) read = before.$(read, uv);
  let color = read.xyz;
  let coverage = d.f32(1);
  if (premultiplied.$) coverage = read.w;

  if (glowing.$) {
    const light = glow(uv) * settingsOf.$.glowIntensity;
    color += light;
    if (premultiplied.$) {
      coverage = std.saturate(coverage + std.max(light.x, std.max(light.y, light.z)));
    }
  }

  // Unpremultiply colour before tone mapping and grading
  if (premultiplied.$) color = color / std.max(coverage, 0.0001);
  let multiplier = settingsOf.$.exposure;
  if (adapting.$) multiplier = multiplier * current.$;
  color = color * multiplier;
  if (toneOf.$ !== null) color = toneOf.$(color);
  return d.vec4f(color, coverage);
};

/**
 * Samples the source with glow, exposure and tone mapping at output UV coordinates from 0 to 1.
 * This is the colour passed to `grade`. Call it only from the final pass `grade` function.
 */
export const picture = (uv: d.v2f) => {
  'use gpu';
  return shade(uv).xyz;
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
  const { format, tone = neutral, filter = 'linear', grade, glow: glowSource } = options;
  const source = sourceOf(options);
  const added = glowSource == null ? undefined : sourceOf({ source: glowSource });
  const sameTexture = added === options.source;
  const shared = sharedOf(root, options.shared);
  const adapted = options.exposure;
  const srgbOutput = format.endsWith('-srgb');
  const encode = options.encode ?? !srgbOutput;
  const covered = options.alpha === 'premultiplied';

  const settings = root.createUniform(Settings, { ...defaults, ...options.settings });
  const regions = root.createUniform(Regions);
  const sampler = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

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

  const cfg = adapted ? root.pipe(adapted.inject()) : root;
  const pipeline = (shared ? cfg.pipe(shared.inject()) : cfg)
    .with(before, options.beforeTone ?? null)
    .with(settingsOf, settings)
    .with(regionsOf, regions)
    .with(samplerOf, () => sampler.$)
    .with(sharp, filter === 'sharp')
    .with(glowing, added !== undefined)
    .with(adapting, adapted !== undefined)
    .with(premultiplied, covered)
    .with(toneOf, tone)
    .createRenderPipeline({
      vertex: common.fullScreenTriangle,
      fragment,
      targets: { format },
    })
    .$name('finish');

  const glowGroup = memo((texture: FloatTexture) =>
    root.createBindGroup(glowLayout, { glow: texture }),
  );

  // Keep a group for every source texture, so any number of sources taking turns binds nothing
  // new once each has drawn
  const bound = new WeakMap<FloatTexture, (light?: FloatTexture) => typeof pipeline>();
  const boundTo = (texture: FloatTexture) => {
    let bind = bound.get(texture);
    if (!bind) {
      const read = root.createBindGroup(sourceLayout, { source: texture });
      bind = memo((light?: FloatTexture) =>
        light ? pipeline.with(read).with(glowGroup(light)) : pipeline.with(read),
      );
      bound.set(texture, bind);
    }
    return bind;
  };

  const written = { source: [0, 0] as [number, number], glow: [0, 0] as [number, number] };
  const draw = (pass: TgpuRenderCommands) => {
    const texture = source.output;
    const region = source.region;
    const moved = fitRegion(written.source, texture, region);
    const light = sameTexture ? texture : added?.output;
    const glowMoved =
      light !== undefined &&
      fitRegion(written.glow, light, added === source ? region : added?.region);
    if (moved || glowMoved) regions.write(written);

    pass.setPipeline(boundTo(texture)(light));
    shared?.bind(pass);
    pass.draw(3);
  };

  const into = passInto(covered ? [0, 0, 0, 0] : [0, 0, 0, 1], 'finish');

  return {
    settings,

    initAsync: (compile = pipelines.compile) => compile([pipeline]),

    draw,

    record(target, view, recording) {
      const pass = encoderOf(target).beginRenderPass(into(view, recording?.timestampWrites));
      const viewport = recording?.viewport;
      if (viewport) {
        pass.setViewport(viewport.x, viewport.y, viewport.width, viewport.height, 0, 1);
      }
      draw(pass);
      pass.end();
    },
  };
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
