import * as pipelines from '../pipelines.ts';
import { passInto, sizeOf } from '../memo.ts';
import * as targets from '../targets.ts';
import {
  type Attachable,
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
  type TgpuFragmentFn,
  type TgpuRenderCommands,
  type TgpuRoot,
  type TgpuTexture,
  type TgpuUniform,
  type WithBinding,
} from 'typegpu';
import { encoderOf, type Frame } from '../frames.ts';
import type { Inject } from '../inject.ts';
import * as profiler from '../profiler.ts';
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
    radiance: source.radiance,
  };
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
  texture: Pick<TgpuTexture, 'props'>,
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

/** What an effect draws into: a view, or a target, whose `region` it then follows. */
export type Destination = GPUTextureView | Pick<Attachable, 'view' | 'region'>;

/** A rectangle of the output in pixels, from its top-left corner. */
export interface Viewport {
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
}

export interface RecordOptions extends profiler.Timed {
  /** Draws into this rectangle, such as a letterbox, and clears the rest. Default all of it. */
  readonly viewport?: Viewport;
}

export interface Options {
  /** Supplies the picture read by `sample` and `texel`. */
  readonly source: Rendered;
  /**
   * Returns linear colour at top-left picture coordinates.
   * @gpu
   */
  readonly fragment: (uv: d.v2f) => d.v4f;
  /** Sets the format of what it draws into. */
  readonly format: GPUTextureFormat;
  /** Supplies resources read by `fragment`. Default none. */
  readonly shared?: readonly bindings.Shareable[] | bindings.Shared;
  /** Selects the active part of the picture. Default the source region or the whole texture. */
  readonly region?: SizeSource;
  /** Names the pipeline. Default `post`. */
  readonly label?: string;
}

export interface Effect extends pipelines.Warmable {
  /** Compiles the pipeline. */
  initAsync(compile?: pipelines.Compile): Promise<void>;
  /** Draws into a render pass you opened. */
  draw(pass: TgpuRenderCommands): void;
  /** Records a pass of its own that draws into a view or a target. */
  record(target: Frame | TgpuCommandEncoder, into: Destination, options?: RecordOptions): void;
}

const sourceLayout = /* @__PURE__ */ bindings.layout({ source: { texture: d.texture2d(d.f32) } });
const outside = (): never => {
  throw new Error(
    'Unfilled post.sample or post.texel. Use them in the fragment of an effect or the grade of a final pass.',
  );
};
const read = /* @__PURE__ */ tgpu.accessor(d.texture2d(d.f32), outside);
const active = /* @__PURE__ */ tgpu.accessor(d.vec2f, outside);
/** @hidden */
export const filtering = /* @__PURE__ */ tgpu.accessor(d.sampler(), outside);

/** Samples the active picture with linear filtering, stopping at its edge texels. */
export const sample = /* @__PURE__ */ tgpu.fn(
  [d.vec2f],
  d.vec4f,
)((uv) => {
  'use gpu';
  const part = active.$;
  const size = d.vec2f(std.textureDimensions(read.$));
  return std.textureSampleLevel(read.$, filtering.$, within((uv * part) / size, part, size), 0);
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
 * @owns 1 or 2 buffers, a sampler, a pipeline, targets, bindings with shared parts:
 * every effect keeps the active size, FXAA its settings and `picture` a texture for its result.
 * @allocates on first use and change: bind groups for a new source or shared resources, and a
 * picture's texture for a new size
 * @records one triangle in the caller's pass or a pass on the supplied view, after whatever wrote
 * the source
 *
 * @returns an effect you draw into a pass or record on a view
 */
export function create<T>(
  root: TgpuRoot,
  options: {
    readonly [K in keyof Options]: K extends 'source' ? T & RenderedInput<T> : Options[K];
  },
): Effect;
export function create(root: TgpuRoot, options: Options): Effect {
  const { fragment: pixel } = options;
  const fragment = tgpu.fragmentFn({ in: { uv: d.vec2f }, out: d.vec4f })(({ uv }) => {
    'use gpu';
    return pixel(uv);
  });
  return effect(root, { ...options, fragment });
}

/** What the kit's own effects set beyond `Options`. */
interface Internals {
  /** Takes the `uv`, and built-ins its type leaves out. */
  readonly fragment: TgpuFragmentFn<{ uv: d.Vec2f }, d.Vec4f>;
  /** Binds these with the source. Default none. */
  readonly parts?: readonly bindings.Shareable[];
  readonly fill?: Inject;
  /** Clears what a viewport leaves. Default transparent. */
  readonly clear?: GPUColor;
  /** Runs before each draw. Default nothing. */
  readonly prepare?: () => void;
}

/** @hidden */
export function effect(root: TgpuRoot, options: Omit<Options, 'fragment'> & Internals) {
  const { format, fragment, shared = [], parts = [], label = 'post', prepare } = options;
  const source = sourceOf(options);
  const own = sourceLayout.bind({ source });
  const listed = 'inject' in shared ? [] : shared;
  const groups = [bindings.share(root, [own, ...parts, ...listed])];
  if ('inject' in shared) groups.push(shared);
  const part = root.createUniform(d.vec2f);
  const sampler = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const shares = groups.reduce<WithBinding>((cfg, group) => cfg.pipe(group.inject()), root);
  const pipeline = (options.fill ? shares.pipe(options.fill) : shares)
    .with(read, () => own.$.source)
    .with(active, part)
    .with(filtering, () => sampler.$)
    .createRenderPipeline({ vertex: common.fullScreenTriangle, fragment, targets: { format } })
    .$name(label);

  const written: [number, number] = [0, 0];
  const draw = (pass: TgpuRenderCommands) => {
    if (fitRegion(written, source.output, source.region)) part.write(written);
    prepare?.();
    pass.setPipeline(pipeline);
    for (const group of groups) group.bind(pass);
    pass.draw(3);
  };
  const into = passInto(options.clear, label);

  return {
    initAsync: (compile = pipelines.compile) => compile([pipeline]),
    draw,

    record(target, destination, recording) {
      const handle = 'view' in destination ? destination : undefined;
      const view = handle?.view ?? (destination as GPUTextureView);
      const pass = encoderOf(target).beginRenderPass(into(view, recording?.timestampWrites));
      const region = recording?.viewport ?? handle?.region;
      if (region) {
        const { x = 0, y = 0 } = region as Partial<Viewport>;
        pass.setViewport(x, y, region.width, region.height, 0, 1);
      }
      draw(pass);
      pass.end();
    },
  } satisfies Effect;
}

/** A picture an effect draws into a texture of its own, for the effects after it to read. */
export interface Picture extends Rendered, pipelines.Warmable, Disposable {
  /** Provides the picture, or the source while off. */
  readonly output: FloatTexture;
  /** Gives the part of `output` that holds the picture. */
  readonly region: SizeSource;
  /** Reports whether `record` draws this frame, from the `enabled` option. */
  readonly enabled: boolean;
  /** Compiles the pipeline. */
  initAsync(compile?: pipelines.Compile): Promise<void>;
  /** Records the pass after whatever wrote the source. Records nothing while off. */
  record(target: Frame | TgpuCommandEncoder, options?: profiler.Timed): void;
  /** Destroys the texture. */
  destroy(): void;
}

export interface PictureOptions extends Omit<Options, 'format'> {
  /**
   * Turns the effect on or off, read at every `record`. While off, `output` is the source. Default
   * always on.
   * @cpu
   */
  readonly enabled?: () => boolean;
}

/**
 * Creates an effect that keeps its picture in an `rgba16float` texture the size of its source, so
 * bloom, the final pass or another effect takes it as their `source`.
 *
 * @returns a picture you record every frame and destroy
 */
export function picture<T>(
  root: TgpuRoot,
  options: {
    readonly [K in keyof PictureOptions]: K extends 'source'
      ? T & RenderedInput<T>
      : PictureOptions[K];
  },
): Picture;
export function picture(root: TgpuRoot, options: PictureOptions): Picture {
  const { enabled = () => true } = options;
  const source = sourceOf(options);
  const full = sizeOf(source);
  const held = targets.create(root, full, { picture: targets.HDR });
  const drawing = create(root, { ...options, format: targets.HDR.format });
  const into = {
    get view() {
      return held.picture.view;
    },
    get region() {
      return source.region ?? full;
    },
  };
  return {
    get output() {
      return enabled() ? held.picture.output : source.output;
    },
    get region() {
      return into.region;
    },
    get enabled() {
      return enabled();
    },
    initAsync: drawing.initAsync,

    record(target, timing) {
      if (enabled()) drawing.record(target, into, timing);
      else if (timing?.timestampWrites) profiler.untimedFrame(target, timing.timestampWrites);
    },

    destroy: held.destroy,
    [Symbol.dispose]: held.destroy,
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

/** Returns a texture that sampling leaves as the screen shows it, or throws. */
const encoded = (texture: FloatTexture) => {
  const { format } = texture.props;
  if (!format.endsWith('-srgb')) return texture;
  throw new Error(
    `FXAA uses encoded colour to detect edges. Sampling ${format} decodes that colour. Draw the picture into ${format.replace('-srgb', '')} instead.`,
  );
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
    ...create(root, {
      source: {
        get output() {
          return encoded(options.source.output);
        },
        get region() {
          return options.region ?? options.source.region;
        },
      },
      format,
      fragment,
      label: 'fxaa',
    }),
  };
}
