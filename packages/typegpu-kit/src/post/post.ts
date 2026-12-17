import * as pipelines from '../pipelines.ts';
import { memo, passInto } from '../memo.ts';
import {
  type Attachable,
  type FloatFormat,
  type FloatTexture,
  type Rendered,
  type RenderedInput,
  type SizeSource,
} from '../targets.ts';
import { srgbToLinear } from '@typegpu/color';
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
import { encoderOf, type Frame } from '../frames.ts';
import type * as profiler from '../profiler.ts';
import * as bindings from '../bindings.ts';

export type { Rendered, FloatTexture } from '../targets.ts';

export type Pixel = (color: d.v4f, uv: d.v2f) => d.v4f;

/** @hidden */
export function sourceOf({
  source,
  region,
}: {
  source: Rendered;
  region?: SizeSource | undefined;
}): Rendered {
  if (!source || typeof source !== 'object' || !('output' in source)) {
    throw new TypeError('Pass a sampled picture handle with an output property or getter.');
  }
  if (region === undefined) return source;
  return {
    get output() {
      return source.output;
    },
    region,
  };
}

/** @hidden */
export function sharedOf(root: TgpuRoot, shared: Options['shared']) {
  if (!shared || 'inject' in shared) return shared;
  return shared.length ? bindings.share(root, shared) : undefined;
}

/**
 * Stores the size of the part of `texture` that `region` selects, at most the texture, in `size`.
 *
 * @param size where the width and height in texels go
 * @param texture the texture a source returned
 * @param region the active region
 * @returns whether the size changed
 */
export const fitRegion = (
  size: number[],
  texture: FloatTexture,
  region: SizeSource | undefined,
): boolean => {
  const [width, height = 1] = texture.props.size;
  const fitWidth = Math.max(1, Math.min(width, region?.width ?? width));
  const fitHeight = Math.max(1, Math.min(height, region?.height ?? height));
  const changed = size[0] !== fitWidth || size[1] !== fitHeight;
  size[0] = fitWidth;
  size[1] = fitHeight;
  return changed;
};

/** Clamps texture coordinates to a region in texels, so filtering reads nothing beyond its edge. */
export const within = (at: d.v2f, region: d.v2f, size: d.v2f) => {
  'use gpu';
  return std.clamp(at, 0.5 / size, (region - 0.5) / size);
};

/** A renderable colour target handle that `post.create` draws into directly. */
export type Destination = Attachable & {
  readonly format: FloatFormat;
  readonly output?: { readonly props: { readonly size: readonly number[] } };
  readonly region?: SizeSource;
  readonly spec?: { readonly format: GPUTextureFormat; readonly samples?: number };
};

interface CommonOptions {
  /** Supplies the picture read by `sample` and `texel`. */
  readonly source: Rendered;
  /**
   * Returns linear colour at top-left picture coordinates.
   * @gpu
   */
  readonly fragment: (uv: d.v2f) => d.v4f;
  /** Supplies resources read by `fragment`. Default none. */
  readonly shared?: readonly bindings.Shareable[] | bindings.Shared;
  /** Selects the active part of the picture. Default the source region or the whole texture. */
  readonly region?: SizeSource;
  /** Names the pipeline. Default `post`. */
  readonly label?: string;
}

export interface Options extends CommonOptions {
  /** Sets the output texture format. */
  readonly format: GPUTextureFormat;
  readonly target?: never;
}

export interface TargetOptions extends CommonOptions {
  /** Draws directly into this colour target handle; `record` resolves its `view` each frame. */
  readonly target: Destination;
  readonly format?: never;
}

export interface Effect extends pipelines.Warmable {
  initAsync(compile?: pipelines.Compile): Promise<void>;
  draw(pass: TgpuRenderCommands): void;
  record(target: Frame | TgpuCommandEncoder, view: GPUTextureView, options?: profiler.Timed): void;
}

export interface TargetEffect extends pipelines.Warmable {
  initAsync(compile?: pipelines.Compile): Promise<void>;
  draw(pass: TgpuRenderCommands): void;
  record(target: Frame | TgpuCommandEncoder, options?: profiler.Timed): void;
}

export interface RenderedEffect extends TargetEffect, Rendered {
  readonly output: FloatTexture;
  readonly region: SizeSource;
}

const sourceLayout = /* @__PURE__ */ tgpu.bindGroupLayout({
  source: { texture: d.texture2d(d.f32) },
});
const outside = (): never => {
  throw new Error('Unfilled post.sample or post.texel. Use them in the fragment of post.create.');
};
const active = /* @__PURE__ */ tgpu.accessor(d.vec2f, outside);
const filtering = /* @__PURE__ */ tgpu.accessor(d.sampler(), outside);

/** Samples the active picture with linear filtering, stopping at its edge texels. */
export const sample = /* @__PURE__ */ tgpu.fn(
  [d.vec2f],
  d.vec4f,
)((uv) => {
  'use gpu';
  const part = active.$;
  const size = d.vec2f(std.textureDimensions(sourceLayout.$.source));
  return std.textureSampleLevel(
    sourceLayout.$.source,
    filtering.$,
    within((uv * part) / size, part, size),
    0,
  );
});

/** Returns one source texel in active picture coordinates. */
export const texel = /* @__PURE__ */ tgpu.fn(
  [],
  d.vec2f,
)(() => {
  'use gpu';
  return 1 / active.$;
});

/**
 * Draws a full-screen triangle. The fragment chooses every tap with `post.sample`.
 * @owns 1 or 2 buffers, a sampler, a pipeline, source bind groups, bindings with shared parts:
 * both passes keep the active size. FXAA also keeps its settings.
 * @allocates on first use and change: bind groups for a new source or shared resources
 * @records one triangle in the caller's pass or a pass on the supplied view
 *
 * @returns an effect you draw into a pass or record on a view
 */
export function create<T>(
  root: TgpuRoot,
  options: {
    readonly [K in keyof Options]: K extends 'source' ? T & RenderedInput<T> : Options[K];
  },
): Effect;
export function create<T, D extends Destination & Rendered>(
  root: TgpuRoot,
  options: {
    readonly [K in keyof TargetOptions]: K extends 'source'
      ? T & RenderedInput<T>
      : K extends 'target'
        ? D
        : TargetOptions[K];
  },
): RenderedEffect;
export function create<T>(
  root: TgpuRoot,
  options: {
    readonly [K in keyof TargetOptions]: K extends 'source'
      ? T & RenderedInput<T>
      : TargetOptions[K];
  },
): TargetEffect;
export function create(
  root: TgpuRoot,
  options: Options | TargetOptions,
): Effect | TargetEffect | RenderedEffect {
  if ('target' in options && options.target !== undefined) {
    const { target: destination, ...rest } = options;
    if (destination.transient) {
      throw new Error(
        'post.create cannot draw into a transient target. Set transient: false to preserve it.',
      );
    }
    if ((destination.spec?.samples ?? 1) > 1) {
      throw new Error(
        'post.create draws into single-sampled targets only; resolve multisampled targets first.',
      );
    }
    const base = effect(root, { ...rest, format: destination.format });
    const into = passInto();
    const record: TargetEffect['record'] = (frame, timing) => {
      const pass = encoderOf(frame).beginRenderPass(
        into(destination.view, timing?.timestampWrites),
      );
      const region = destination.region;
      const size = destination.output?.props.size;
      if (region && size && (region.width < size[0] || region.height < (size[1] ?? 1))) {
        pass.setViewport(0, 0, region.width, region.height, 0, 1);
      }
      base.draw(pass);
      pass.end();
    };
    if ('output' in destination) {
      const rendered = destination as Destination & Rendered;
      const fallbackRegion: SizeSource = {
        get width() {
          return rendered.output.props.size[0];
        },
        get height() {
          return rendered.output.props.size[1] ?? 1;
        },
      };
      return {
        initAsync: base.initAsync,
        draw: base.draw,
        record,
        get output() {
          return rendered.output;
        },
        get region() {
          return rendered.region ?? fallbackRegion;
        },
      };
    }
    return {
      initAsync: base.initAsync,
      draw: base.draw,
      record,
    };
  }
  return effect(root, options as Options);
}

function effect(root: TgpuRoot, options: Options, encoded = false): Effect {
  const { format, fragment: pixel, label = 'post' } = options;
  const source = sourceOf(options);
  const shared = sharedOf(root, options.shared);
  const part = root.createUniform(d.vec2f);
  const sampler = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const fragment = tgpu.fragmentFn({ in: { uv: d.vec2f }, out: d.vec4f })(({ uv }) => {
    'use gpu';
    return pixel(uv);
  });
  const pipeline = (shared ? root.pipe(shared.inject()) : root)
    .with(active, part)
    .with(filtering, () => sampler.$)
    .createRenderPipeline({
      vertex: common.fullScreenTriangle,
      fragment,
      targets: { format },
    })
    .$name(label);

  const bound = memo((texture: FloatTexture) => {
    const { format: stored } = texture.props;
    if (encoded && stored.endsWith('-srgb')) {
      throw new Error(
        `FXAA uses encoded colour to detect edges. Sampling ${stored} decodes that colour. Draw the picture into ${stored.replace('-srgb', '')} instead.`,
      );
    }
    return pipeline.with(root.createBindGroup(sourceLayout, { source: texture }));
  });

  const written: [number, number] = [0, 0];
  const draw = (pass: TgpuRenderCommands) => {
    const texture = source.output;
    if (fitRegion(written, texture, source.region)) part.write(written);
    pass.setPipeline(bound(texture));
    shared?.bind(pass);
    pass.draw(3);
  };

  const into = passInto();

  return {
    initAsync: (compile = pipelines.compile) => compile([pipeline]),

    draw,

    record(target, view, timing) {
      const pass = encoderOf(target).beginRenderPass(into(view, timing?.timestampWrites));
      draw(pass);
      pass.end();
    },
  };
}

export const FxaaSettings = /* @__PURE__ */ d.struct({
  /** Sets the minimum contrast to smooth, as a fraction of the brightest local luma. */
  edge: d.f32,
  /** Sets the minimum contrast to smooth in dark areas where the `edge` fraction is too small. */
  floor: d.f32,
  /** Sets how much to soften detail smaller than a pixel, from 0 to 1. */
  subpixel: d.f32,
});

/** These settings match FXAA 3.11 at its default quality. */
export const fxaaDefaults: d.Infer<typeof FxaaSettings> = {
  edge: 0.166,
  floor: 0.0833,
  subpixel: 0.75,
};

export interface FxaaOptions {
  /** Sets the output format, such as the canvas format. */
  readonly format: GPUTextureFormat;
  /**
   * Provides an encoded picture in display range, such as an `rgba8unorm` target drawn by the
   * final pass. `draw` reads it on every call and throws for `-srgb` formats, which decode on sampling.
   */
  readonly source: Rendered;
  /**
   * Selects the source region from its top-left corner, such as `screen.ldr.region` when drawing below
   * full resolution. FXAA stretches it over the output. `draw` reads it on every call. Default the
   * region of a rendered `source`, else the whole texture.
   */
  readonly region?: SizeSource;
  /**
   * Sets initial values over `fxaaDefaults`. Default `fxaaDefaults`, with edge 0.166, floor 0.0833 and
   * subpixel 0.75.
   */
  readonly settings?: Partial<d.InferInput<typeof FxaaSettings>>;
}

export interface Fxaa extends Effect {
  /**
   * Holds `fxaaDefaults` with overrides from `settings`. Use `patch` to upload only the fields you
   * supply.
   */
  readonly settings: TgpuUniform<typeof FxaaSettings>;
}

/**
 * These search steps use texels in each direction along an edge. The last step estimates the
 * remaining length when the edge has not ended.
 */
const STEPS = [1, 1.5, 2, 4];
const GUESS = 12;
const LUMA = /* @__PURE__ */ d.vec3f(0.299, 0.587, 0.114);

const lumaAt = (at: d.v2f) => {
  'use gpu';
  return std.dot(sample(at).xyz, LUMA);
};

/**
 * Creates an FXAA 3.11 pass at the default quality. It smooths edges after the source is in
 * display range. Each pixel follows its edge in both directions to estimate its length, then
 * samples across the edge. It draws one triangle into the caller pass.
 *
 * @param options.source the picture as the screen shows it, read at every `draw`
 * @param options.region the part of the source that holds the picture, read at every `draw`
 * @returns a pass you draw every frame
 */
export function fxaa<T>(
  root: TgpuRoot,
  options: {
    readonly [K in keyof FxaaOptions]: K extends 'source' ? T & RenderedInput<T> : FxaaOptions[K];
  },
): Fxaa;
export function fxaa(root: TgpuRoot, options: FxaaOptions): Fxaa {
  const { format } = options;

  const srgbOutput = format.endsWith('-srgb');
  const settings = root.createUniform(FxaaSettings, { ...fxaaDefaults, ...options.settings });
  const smoothed = (uv: d.v2f) => {
    'use gpu';
    const stepSize = texel();
    const centre = sample(uv);
    const middle = std.dot(centre.xyz, LUMA);
    // Texture y increases downwards
    const up = lumaAt(uv - d.vec2f(0, stepSize.y));
    const down = lumaAt(uv + d.vec2f(0, stepSize.y));
    const left = lumaAt(uv - d.vec2f(stepSize.x, 0));
    const right = lumaAt(uv + d.vec2f(stepSize.x, 0));

    const brightest = std.max(std.max(std.max(up, down), std.max(left, right)), middle);
    const darkest = std.min(std.min(std.min(up, down), std.min(left, right)), middle);
    const contrast = brightest - darkest;
    // At zero contrast, zero thresholds would divide 0 by 0 below
    if (contrast <= 0 || contrast < std.max(settings.$.floor, brightest * settings.$.edge)) {
      return centre;
    }

    const upLeft = lumaAt(uv - stepSize);
    const downRight = lumaAt(uv + stepSize);
    const upRight = lumaAt(uv + d.vec2f(stepSize.x, -stepSize.y));
    const downLeft = lumaAt(uv + d.vec2f(-stepSize.x, stepSize.y));

    const around = (2 * (up + down + left + right) + upLeft + upRight + downLeft + downRight) / 12;
    const apart = std.smoothstep(0, 1, std.abs(around - middle) / contrast);
    const subpixel = apart * apart * settings.$.subpixel;

    // Detect horizontal edges through vertical luma differences
    const acrossY =
      std.abs(up + down - 2 * middle) * 2 +
      std.abs(upLeft + downLeft - 2 * left) +
      std.abs(upRight + downRight - 2 * right);
    const acrossX =
      std.abs(left + right - 2 * middle) * 2 +
      std.abs(upLeft + upRight - 2 * up) +
      std.abs(downLeft + downRight - 2 * down);
    const alongX = acrossY >= acrossX;

    let across = std.select(d.vec2f(stepSize.x, 0), d.vec2f(0, stepSize.y), alongX);
    let opposite = std.select(right, down, alongX);
    const before = std.select(left, up, alongX);
    if (std.abs(before - middle) >= std.abs(opposite - middle)) {
      across *= -1;
      opposite = before;
    }
    const gradient = std.abs(opposite - middle);

    const along = std.select(d.vec2f(0, stepSize.y), d.vec2f(stepSize.x, 0), alongX);
    const edge = uv + across * 0.5;
    const average = (middle + opposite) * 0.5;
    const enough = gradient * 0.25;
    let ahead = d.vec2f(edge);
    let behind = d.vec2f(edge);
    let aheadEnd = d.f32(0);
    let behindEnd = d.f32(0);
    let aheadDone = false;
    let behindDone = false;
    for (const step of tgpu.unroll(STEPS)) {
      if (!aheadDone) {
        ahead += along * step;
        aheadEnd = lumaAt(ahead) - average;
        aheadDone = std.abs(aheadEnd) >= enough;
      }
      if (!behindDone) {
        behind -= along * step;
        behindEnd = lumaAt(behind) - average;
        behindDone = std.abs(behindEnd) >= enough;
      }
    }
    if (!aheadDone) ahead = ahead + along * GUESS;
    if (!behindDone) behind = behind - along * GUESS;

    const toAhead = std.dot(ahead - uv, along) / std.dot(along, along);
    const toBehind = std.dot(uv - behind, along) / std.dot(along, along);
    const nearer = std.min(toAhead, toBehind);
    const end = std.select(behindEnd, aheadEnd, toAhead <= toBehind);
    let shift = 0.5 - nearer / (toAhead + toBehind);
    if (end < 0 === middle < average) shift = 0;
    return sample(uv + across * std.max(shift, subpixel));
  };

  const fragment = (uv: d.v2f) => {
    'use gpu';
    const color = smoothed(uv);
    // Decode before writing an -srgb target to prevent encoding the source twice
    if (srgbOutput) return d.vec4f(srgbToLinear(color.xyz), color.w);
    return color;
  };
  return {
    settings,
    ...effect(
      root,
      {
        source: options.source,
        format,
        fragment,
        label: 'fxaa',
        ...(options.region && { region: options.region }),
      },
      true,
    ),
  };
}
