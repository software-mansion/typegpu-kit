/**
 * @module
 * @requires float32-filterable optional permits filtering single-sampled 32-bit float targets
 * @binds 0 storage: one sampled texture per shared target
 * @allocates on first fit and resize: one texture per target and its views
 * @owns a texture per target: replaced as a set when the size changes
 * @records `fit()` before the passes that use the targets; it returns true after a rebuild.
 */

import {
  d,
  type TgpuAccessor,
  type TgpuLayoutEntry,
  type RenderFlag,
  type SampledFlag,
  type StorageFlag,
  type TgpuRoot,
  type TgpuTexture,
} from 'typegpu';
import * as bindings from './bindings.ts';
import type { Timing } from './profiler.ts';
import type { Accept, Checked, Produces } from './inject.ts';
import type { Frame, Outcome } from './frames.ts';

interface Common {
  readonly render?: true;
  readonly format: GPUTextureFormat;
  /**
   * Scales each side relative to the set size. Rounds up to whole pixels, with a minimum of 1.
   * Default 1.
   */
  readonly scale?: number;
  /**
   * Sets the sample count per pixel. Multisampled targets cannot be storage textures or have mip
   * levels. They are transient unless sampled or given `transient: false`. Default 1.
   */
  readonly samples?: number;
}

interface Kept extends Common {
  /**
   * Sets the requested mip level count, with one attachment view per level in `levels`. The size
   * limits the count, so `levels` may be shorter. A 16×9 target has at most 5 levels. Default 1.
   */
  readonly mips?: number;
  /** Allows binding the target as a sampled texture. Default false. */
  readonly sampled?: boolean;
  /**
   * Allows binding the target as a storage texture if TypeGPU supports its format for storage.
   * Default false.
   */
  readonly storage?: boolean;
  /**
   * Keeps multisampled target contents for a later pass to load. Set to `false` to preserve them.
   * Default `true` for a multisampled target that is neither sampled nor stored, otherwise
   * `false`.
   */
  readonly transient?: false;
  /**
   * Values above 1 make a 2D array with one attachment view per layer in
   * `layers`. A description given `layers` draws into one layer per pass, and shaders sample the
   * whole array as `texture_2d_array` or `texture_depth_2d_array`. Layered attachments have one
   * sample and one mip level. Default 1.
   */
  readonly layers?: number;
}

interface Stored extends Kept {
  readonly format: d.WgslStorageTextureProps['format'];
  readonly storage: true;
}

interface Unstored extends Kept {
  readonly storage?: false;
}

interface Transient extends Common {
  /**
   * Discards target contents at the end of each pass and clears at the start. Uses memoryless
   * attachments where `GPUTextureUsage.TRANSIENT_ATTACHMENT` exists, or plain attachments
   * elsewhere. Cannot be sampled. Use for MSAA colour and depth. Default `true` for a multisampled
   * target that is neither sampled nor stored, otherwise `false`.
   */
  readonly transient: true;
  readonly mips?: 1;
  readonly sampled?: never;
  readonly storage?: never;
  readonly layers?: never;
}

interface StorageOnly extends Omit<Stored, 'render' | 'samples' | 'transient'> {
  readonly render: false;
  readonly samples?: never;
  readonly transient?: never;
}

export type PersistentSpec = Unstored | Stored | StorageOnly;
export type Spec = PersistentSpec | Transient;

export const HDR = { format: 'rgba16float', sampled: true } as const;
export const DEPTH = { format: 'depth24plus', sampled: true } as const;

/** Supplies a size in pixels, such as a canvas surface. Read at each `fit`. */
export interface SizeSource {
  /** Reports the width in pixels. */
  readonly width: number;
  /** Reports the height in pixels. */
  readonly height: number;
  /** Reports pixels per point, as a surface's `pixelRatio` does. Default 1. */
  readonly pixelRatio?: number;
}

/**
 * Provides a destination for frames, such as a canvas from `web.surface` or `native.surface`, or a
 * texture from `offscreenSurface` in a test. Pass the frame to `view` for code that works with
 * every destination.
 */
export interface Surface extends SizeSource, Disposable {
  /** Reports the format of its textures, which pipelines that draw into it target. */
  readonly format: GPUTextureFormat;
  /** Reports the drawing-buffer size in pixels. */
  readonly width: number;
  /** Reports the drawing-buffer height in pixels. */
  readonly height: number;
  /**
   * Reports drawing-buffer pixels per CSS pixel or point after applying the cap. A one-point line
   * uses this many drawing-buffer pixels.
   */
  readonly pixelRatio: number;
  /**
   * Returns a view of the current texture, created once per texture. React Native requires the
   * frame to present after submission.
   */
  view(frame: Frame): GPUTextureView;
  /**
   * Releases the drawing destination. Canvas surfaces unconfigure their contexts. Web surfaces
   * also stop observing the canvas, and leave it configured if another surface configured it since.
   * Also `[Symbol.dispose]`.
   */
  destroy(): void;
}

/**
 * Fixes the drawing-buffer size in pixels regardless of layout or screen changes. Accepted by each
 * surface's `setSize`.
 */
export interface FixedSize {
  readonly width: number;
  readonly height: number;
  /** Sets the surface's reported pixels per scene point. Default 1. */
  readonly pixelRatio?: number;
}

/**
 * Scales the source dimensions and pixels per point by `scale`. A function scale is read at every access, so targets
 * and cameras following this size also follow its changes.
 *
 * @param source the size it scales, such as a surface
 * @param scale a factor, or a function that returns it
 * @returns a size that targets and cameras can follow
 */
export function scaled(source: SizeSource, scale: number | (() => number)): SizeSource {
  const factor = typeof scale === 'number' ? () => scale : scale;

  return {
    get width() {
      return source.width * factor();
    },

    get height() {
      return source.height * factor();
    },

    get pixelRatio() {
      return (source.pixelRatio ?? 1) * factor();
    },
  };
}

/**
 * Rounds a length up to whole pixels, but not for a floating-point error, as in 1.1 * 100 =
 * 110.00000000000001.
 *
 * @hidden
 */
export const pixels = (size: number) => Math.max(1, Math.ceil(size - 1e-6));

/** @hidden */
export type FloatFormat = Exclude<GPUTextureFormat, `${string}int` | `depth${string}` | 'stencil8'>;

/**
 * This type accepts a single-sampled 2D texture read as floats, such as a sampled target, bloom
 * output or TAA output. Post-processing passes read mip 0. Filtering 32-bit float formats
 * requires `float32-filterable`.
 */
export type FloatTexture = TgpuTexture<{
  size: readonly number[];
  format: FloatFormat;
  sampleCount?: 1;
}> &
  SampledFlag;

type DepthFormat = 'depth16unorm' | 'depth24plus' | 'depth32float';

/**
 * This type accepts a sampled depth target without stencil, using `depth16unorm`, `depth24plus`
 * or `depth32float`, as the modules that read depth take it.
 */
export type Depth = TgpuTexture<{ size: readonly number[]; format: DepthFormat; sampleCount?: 1 }> &
  SampledFlag;

export type Rendered = Produces<FloatTexture> & { readonly region?: SizeSource | undefined };

/** @hidden */
export type RenderedInput<T> = Accept<
  Rendered,
  T extends (...args: never[]) => unknown
    ? 'Pass a target or { output } instead of a function'
    : T extends { readonly output: unknown }
      ? T extends Rendered
        ? never
        : T extends { readonly spec: { readonly sampled: true } }
          ? 'Use a sampled single-sample float target'
          : T extends { readonly spec: Spec }
            ? "Add `sampled: true` to this target's spec"
            : 'Use a sampled single-sample float target'
      : never
>;

/** @hidden */
export type DepthInput<T> = Accept<
  Produces<Depth> & { readonly region?: SizeSource | undefined },
  T extends (...args: never[]) => unknown
    ? 'Pass a target or { output } instead of a function'
    : T extends { readonly output: unknown }
      ? T extends Produces<Depth>
        ? never
        : T extends { readonly spec: { readonly sampled: true } }
          ? 'Use a sampled single-sample depth target without stencil'
          : T extends { readonly spec: Spec }
            ? "Add `sampled: true` to this target's spec"
            : 'Use a sampled single-sample depth target without stencil'
      : never
>;

type Texture<S extends Spec> = TgpuTexture<
  {
    size: S extends { layers: 1 }
      ? [number, number]
      : S extends { layers: number }
        ? [number, number, number]
        : [number, number];
    format: S['format'];
  } & (S extends { samples: infer N extends number } ? { sampleCount: N } : {}) &
    (S extends { mips: number } ? { mipLevelCount: number } : {})
> &
  (S extends { render: false } ? {} : RenderFlag) &
  (S extends { sampled: true } ? SampledFlag : {}) &
  (S extends { storage: true } ? StorageFlag : {});

export interface Options {
  /**
   * Sets the fraction of each side to draw, capped at 1 and read at each `fit()`. Textures keep
   * the source size, so changing resolution allocates nothing. Passes use viewports for the drawn
   * regions, and sampling reads only those regions. Default 1.
   * @cpu
   */
  readonly resolution?: number | (() => number) | Pick<Resolution, 'scale'>;
}

/** Keeps every key of a specs literal, as the general `Spec` where the literal is not one. */
type Specs<S> = {
  readonly [K in keyof S]: NonNullable<S[K]> extends Spec ? NonNullable<S[K]> : Spec;
};

type Channel<F> = F extends `${string}uint` | 'stencil8'
  ? d.U32
  : F extends `${string}sint`
    ? d.I32
    : d.F32;
type Many<N> = N extends 1 ? false : N extends number ? true : false;

export type Read<S extends Spec> = S['format'] extends `depth${string}`
  ? Many<S['layers']> extends true
    ? d.WgslTextureDepth2dArray
    : Many<S['samples']> extends true
      ? d.WgslTextureDepthMultisampled2d
      : d.WgslTextureDepth2d
  : Many<S['layers']> extends true
    ? d.WgslTexture2dArray<Channel<S['format']>>
    : Many<S['samples']> extends true
      ? d.WgslTextureMultisampled2d<Channel<S['format']>>
      : d.WgslTexture2d<Channel<S['format']>>;

/** What a pass draws into. It stays the same while the set reallocates its texture. */
export interface Attachable<
  F extends GPUTextureFormat = GPUTextureFormat,
> extends Produces<TgpuTexture> {
  readonly spec: Spec;
  readonly format: F;
  /** Reports the part of the texture drawn, in pixels, smaller than it below full resolution. */
  readonly region: SizeSource;
  /** View of the current texture at mip 0, suitable for a render pass attachment. */
  readonly view: GPUTextureView;
  /** Views of every mip level of the current texture, from level 0. */
  readonly levels: readonly GPUTextureView[];
  /** Views of every layer of a 2D array target, or one view for a single layer. */
  readonly layers: readonly GPUTextureView[];
  /** True when the target discards its contents after each pass (memoryless where supported). */
  readonly transient: boolean;
}

export type Target<S extends Spec = Spec, N extends string = string> = Produces<Texture<S>> & {
  /** Key of this target in its `targets.create` declaration. */
  readonly name: N;
  /** Specification passed to `targets.create`. */
  readonly spec: S;
  /** Texture format of this target. */
  readonly format: S['format'];
  /** Active drawn region in pixels, updated by `fit()` under dynamic resolution. */
  readonly region: SizeSource;
  /** Monotonic counter incremented whenever `fit()` reallocates the texture (or a pair swaps). */
  readonly revision: number;
} & (S extends { render: false }
    ? {}
    : Pick<Attachable, 'view' | 'levels' | 'layers' | 'transient'>) &
  (S extends { sampled: true }
    ? {
        /** WGSL sampled texture accessor filled when `part` is shared with a pipeline. */
        readonly $: TgpuAccessor<Read<S>>['$'];
        /** Binding part to pass in `shared: [target]` (or `shared: [target.part]`) to read `$`. */
        readonly part: bindings.Part;
      }
    : {});

export type AnyTarget = Target<Spec>;

interface SetMembers extends SizeSource, Disposable {
  readonly pixelRatio: number;
  readonly memoryless: boolean;
  readonly fitted: boolean;
  /** Allocates on first use and resize. Updates active regions and reports a rebuild. */
  fit(): boolean;
  destroy(): void;
}

export type Targets<S extends Partial<Record<string, Spec>> = Record<never, never>> = SetMembers & {
  readonly [K in keyof S]: Target<NonNullable<S[K]>, K & string>;
};

const reserved = [
  'width',
  'height',
  'pixelRatio',
  'fitted',
  'memoryless',
  'fit',
  'destroy',
] as const satisfies readonly (keyof SetMembers)[];
type ValidSpecs<S> = {
  readonly [K in keyof S]: Accept<
    S[K],
    K extends (typeof reserved)[number]
      ? `'${K}' is a member of every set; rename the target`
      : NonNullable<S[K]> extends Checked<NonNullable<S[K]>, Spec>
        ? never
        : Checked<NonNullable<S[K]>, Spec>
  >;
};

/**
 * Lists the targets in declaration order.
 *
 * @param set the targets to enumerate
 * @returns pairs of names and target handles
 */
export function entries(set: Targets): readonly (readonly [string, AnyTarget])[] {
  return Object.entries(set).filter(([key]) => !reserved.some((name) => name === key));
}

function entry(root: TgpuRoot, spec: Spec): TgpuLayoutEntry {
  const { format } = spec;
  const array = (spec.layers ?? 1) > 1;
  const ms = (spec.samples ?? 1) > 1;
  if (format.startsWith('depth')) {
    return {
      texture: array
        ? d.textureDepth2dArray()
        : ms
          ? d.textureDepthMultisampled2d()
          : d.textureDepth2d(),
    };
  }
  const channel =
    format.endsWith('uint') || format === 'stencil8'
      ? d.u32
      : format.endsWith('sint')
        ? d.i32
        : d.f32;
  const texture = array
    ? d.texture2dArray(channel)
    : ms
      ? d.textureMultisampled2d(channel)
      : d.texture2d(channel);
  const unfilterable =
    channel === d.f32 &&
    (ms || (format.endsWith('32float') && !root.device.features.has('float32-filterable')));
  return unfilterable ? { texture, sampleType: 'unfilterable-float' } : { texture };
}

interface Backing {
  output: TgpuTexture;
  raw: GPUTexture;
  levels: GPUTextureView[];
  layers: GPUTextureView[];
  depth?: GPUTextureView;
}

const internal = /* @__PURE__ */ Symbol('target');
const FITTED = /* @__PURE__ */ Symbol.for('typegpu-kit:target-fitted');
const viewTextures = /* @__PURE__ */ new WeakMap<GPUTextureView, GPUTexture>();

/** @hidden */
export function textureOfView(view: GPUTextureView): GPUTexture | undefined {
  return viewTextures.get(view);
}
interface Source {
  root: TgpuRoot;
  current(): Backing;
  region: SizeSource;
  readonly revision: number;
  readonly fitted: boolean;
}

function transient(spec: Spec) {
  return spec.transient ?? ((spec.samples ?? 1) > 1 && !spec.sampled);
}

function handle(name: string, spec: Spec, source: Source) {
  const { current, region } = source;
  const target = {
    name,
    spec,
    format: spec.format,
    region,
    get revision() {
      return source.revision;
    },
    get output() {
      return current().output;
    },
  };
  Object.defineProperty(target, internal, { value: source });
  Object.defineProperty(target, FITTED, { value: () => source.fitted });
  if (spec.render !== false) {
    Object.defineProperties(target, {
      view: { enumerable: true, get: () => current().levels[0] },
      levels: { enumerable: true, get: () => current().levels },
      layers: { enumerable: true, get: () => current().layers },
      transient: { enumerable: true, value: transient(spec) },
    });
  }
  if (spec.sampled) {
    const input = {
      get output() {
        const backing = current();
        return backing.depth ?? backing.output;
      },
    };
    const layout = bindings.layout({ [name]: entry(source.root, spec) });
    const part = layout.bind(
      { [name]: input } as bindings.Inputs<bindings.Entries>,
      `target '${name}' is read but not shared`,
    );
    Object.defineProperties(target, {
      part: { enumerable: true, value: part },
      $: { enumerable: true, get: () => part.$[name] },
    });
  }
  return target;
}

// TypeGPU limits storage formats in its types. Check untyped specs before allocating, too.
function storageFormat(format: GPUTextureFormat) {
  return (
    /^(r|rg|rgba)(8|16)(unorm|snorm|uint|sint)$/.test(format) ||
    /^(r|rg|rgba)((16|32)float|32[su]int)$/.test(format) ||
    format === 'bgra8unorm' ||
    format === 'rgb10a2unorm' ||
    format === 'rgb10a2uint' ||
    format === 'rg11b10ufloat'
  );
}

function validate(root: TgpuRoot, name: string, spec: Spec) {
  if (reserved.some((key) => key === name))
    throw new Error(`'${name}' is a member of every set; rename the target.`);
  if (spec.scale !== undefined && (!Number.isFinite(spec.scale) || spec.scale <= 0)) {
    throw new RangeError(
      `Target '${name}' requires scale to be a finite number above 0, got ${spec.scale}.`,
    );
  }
  const mipped = (spec.mips ?? 1) > 1;
  if (spec.transient && (spec.sampled || spec.storage || mipped))
    throw new Error(`Target '${name}' is transient. Leave sampling, storage and mip levels off.`);
  const multisampled = (spec.samples ?? 1) > 1;
  if (multisampled && (spec.storage || mipped))
    throw new Error(
      `Target '${name}' is multisampled. Set samples to 1 for storage or mip levels.`,
    );
  if (spec.render === false && !spec.storage)
    throw new Error(`Target '${name}' needs storage: true.`);
  if (spec.storage && !storageFormat(spec.format)) {
    throw new Error(`Target '${name}' cannot use ${spec.format} for storage.`);
  }
  const { layers } = spec;
  if (layers !== undefined) {
    const most = root.device.limits.maxTextureArrayLayers;
    if (!Number.isInteger(layers) || layers < 1 || layers > most)
      throw new RangeError(`Target '${name}' needs 1 to ${most} layers, got ${layers}.`);
    if (layers > 1 && (multisampled || (mipped && spec.render !== false)))
      throw new Error(
        `Target '${name}' sets \`layers\`. Omit \`layers\` to set \`samples\` or \`mips\` above 1.`,
      );
  }
}

function allocate(
  root: TgpuRoot,
  name: string,
  spec: Spec,
  width: number,
  height: number,
  memoryless: boolean,
): Backing {
  const layers = spec.layers ?? 1;
  const mips = Math.min(spec.mips ?? 1, 1 + Math.floor(Math.log2(Math.max(width, height))));
  const output = root
    .createTexture({
      size: layers > 1 ? [width, height, layers] : [width, height],
      format: spec.format,
      sampleCount: spec.samples ?? 1,
      mipLevelCount: mips,
    })
    .$name(name);
  try {
    // The spec checks storage formats before the inferred format widens to GPUTextureFormat.
    const usage = output as unknown as { $usage(...usages: string[]): void };
    if (spec.render !== false) usage.$usage(transient(spec) && memoryless ? 'transient' : 'render');
    if (spec.sampled) usage.$usage('sampled');
    if (spec.storage) usage.$usage('storage');
    const raw = root.unwrap(output);
    const trackView = (view: GPUTextureView) => {
      viewTextures.set(view, raw);
      return view;
    };
    const backing: Backing = { output, raw, levels: [], layers: [] };
    if (spec.sampled && spec.format.endsWith('-stencil8')) {
      backing.depth = trackView(
        raw.createView({
          aspect: 'depth-only',
          format: spec.format === 'depth24plus-stencil8' ? 'depth24plus' : 'depth32float',
          dimension: layers > 1 ? '2d-array' : '2d',
        }),
      );
    }
    if (spec.render !== false) {
      const one = layers > 1 ? ({ dimension: '2d', arrayLayerCount: 1 } as const) : {};
      for (let level = 0; level < mips; level++)
        backing.levels.push(
          trackView(raw.createView({ ...one, baseMipLevel: level, mipLevelCount: 1 })),
        );
      backing.layers.push(backing.levels[0]);
      for (let layer = 1; layer < layers; layer++)
        backing.layers.push(trackView(raw.createView({ ...one, baseArrayLayer: layer })));
    }
    return backing;
  } catch (error) {
    output.destroy();
    throw error;
  }
}

function checkResolution(value: number) {
  if (!Number.isFinite(value) || value <= 0) {
    throw new RangeError(
      `targets.create requires resolution to be a finite number above 0, got ${value}.`,
    );
  }
  return Math.min(1, value);
}

/**
 * Creates stable target handles. Call `fit()` before using their textures or views.
 *
 * @param source the size the targets follow
 * @param specs the format, usage and size rules for each named target
 * @returns a set of targets you fit before drawing and destroy after use
 */
export function create<const S extends Partial<Record<string, object>>>(
  root: TgpuRoot,
  source: SizeSource,
  specs: ValidSpecs<S>,
  options?: Options,
): Targets<Specs<S>>;
export function create(
  root: TgpuRoot,
  source: SizeSource,
  specs: Partial<Record<string, Spec>>,
  options: Options = {},
): Targets {
  const memoryless = 'TRANSIENT_ATTACHMENT' in GPUTextureUsage;
  const maxSize = root.device.limits.maxTextureDimension2D;
  const { resolution: detail = 1 } = options;
  if (typeof detail === 'number') checkResolution(detail);
  const fraction = () =>
    checkResolution(
      typeof detail === 'function' ? detail() : typeof detail === 'number' ? detail : detail.scale,
    );
  let width = 0;
  let height = 0;
  let measured = 0;
  let destroyed = false;
  const set = {
    __proto__: null,
    memoryless,
    get width() {
      return width;
    },
    get height() {
      return height;
    },
    get pixelRatio() {
      return source.pixelRatio ?? 1;
    },
    get fitted() {
      return (
        !destroyed &&
        pixels(source.width) === width &&
        pixels(source.height) === height &&
        fraction() === measured
      );
    },
    fit,
    destroy,
    [Symbol.dispose]: destroy,
  };
  const slots = Object.entries(specs).flatMap(([name, spec]) => {
    if (!spec) return [];
    validate(root, name, spec);
    const slot = {
      root,
      name,
      spec,
      region: {
        width: 0,
        height: 0,
        get pixelRatio() {
          return (source.pixelRatio ?? 1) * (measured || 1) * (spec.scale ?? 1);
        },
      },
      revision: 0,
      get fitted() {
        return set.fitted;
      },
      backing: undefined as Backing | undefined,
      current() {
        if (!slot.backing)
          throw new Error(
            `Target '${name}' ${destroyed ? 'was destroyed' : 'needs fit() before use'}.`,
          );
        return slot.backing;
      },
    };
    Object.defineProperty(set, name, { enumerable: true, value: handle(name, spec, slot) });
    return [slot];
  });
  function release() {
    for (const slot of slots) {
      slot.backing?.output.destroy();
      slot.backing = undefined;
    }
    width = height = 0;
  }
  function destroy() {
    destroyed = true;
    release();
  }
  function fit() {
    if (destroyed) throw new Error('Cannot fit a destroyed target set.');
    const w = pixels(source.width);
    const h = pixels(source.height);
    const resized = w !== width || h !== height;
    const scale = fraction();
    if (resized) {
      release();
      try {
        for (const slot of slots) {
          const factor = slot.spec.scale ?? 1;
          slot.backing = allocate(
            root,
            slot.name,
            slot.spec,
            Math.min(maxSize, pixels(w * factor)),
            Math.min(maxSize, pixels(h * factor)),
            memoryless,
          );
          slot.revision++;
        }
      } catch (error) {
        release();
        throw error;
      }
      width = w;
      height = h;
    }
    if (resized || scale !== measured) {
      for (const slot of slots) {
        const size: readonly number[] = slot.current().output.props.size;
        const factor = slot.spec.scale ?? 1;
        slot.region.width = Math.min(size[0], pixels(w * scale * factor));
        slot.region.height = Math.min(size[1], pixels(h * scale * factor));
      }
      measured = scale;
    }
    return resized;
  }
  return set;
}

export interface Pair<S extends PersistentSpec> {
  readonly read: Target<S>;
  readonly write: Target<S>;
  swap(outcome?: Outcome): void;
}

function normalized(spec: Spec) {
  return [
    spec.format,
    spec.samples ?? 1,
    spec.layers ?? 1,
    spec.mips ?? 1,
    spec.scale ?? 1,
    spec.sampled ?? false,
    spec.storage ?? false,
    spec.render ?? true,
  ];
}

/**
 * Borrows two matching targets. Pass `swap` to `frame.onSettle` to turn only on submission.
 *
 * @param a the initial read target
 * @param b the initial write target
 * @returns read and write handles whose roles you can swap
 */
export function pair<S extends PersistentSpec>(a: Target<S>, b: Target<S>): Pair<S> {
  const first = (a as Target<S> & { [internal]: Source })[internal];
  const second = (b as Target<S> & { [internal]: Source })[internal];
  if (a === b) throw new Error('A pair needs two distinct targets.');
  if (first.root !== second.root) throw new Error('A pair needs targets on the same root.');
  if (transient(a.spec) || transient(b.spec)) throw new Error('A pair needs persistent targets.');
  const other = normalized(b.spec);
  if (normalized(a.spec).some((value, i) => value !== other[i]))
    throw new Error('A pair needs matching target specs.');
  let swaps = 0;
  function side(name: string, offset: number) {
    const selected = () => (swaps % 2 === offset ? first : second);
    function current() {
      const left = first.current();
      const right = second.current();
      if (left.raw === right.raw) throw new Error('A pair needs distinct backing textures.');
      if (
        left.raw.width !== right.raw.width ||
        left.raw.height !== right.raw.height ||
        first.region.width !== second.region.width ||
        first.region.height !== second.region.height
      )
        throw new Error('A pair needs matching full and active extents.');
      return swaps % 2 === offset ? left : right;
    }
    return handle(name, offset === 0 ? a.spec : b.spec, {
      root: first.root,
      current,
      get revision() {
        return swaps + first.revision + second.revision;
      },
      get fitted() {
        return first.fitted && second.fitted;
      },
      region: {
        get width() {
          return selected().region.width;
        },
        get height() {
          return selected().region.height;
        },
        get pixelRatio() {
          return selected().region.pixelRatio ?? 1;
        },
      },
    }) as unknown as Target<S>;
  }
  return {
    read: side(a.name, 0),
    write: side(b.name, 1),
    swap(outcome) {
      if (outcome !== 'discarded') swaps++;
    },
  };
}

export interface ResolutionLevel {
  readonly scale: number;
  readonly ms: number;
  readonly budget: number;
  readonly interval: number;
  readonly source: 'gpu' | 'frameInterval';
}

export interface ResolutionOptions {
  /**
   * Sets the milliseconds the timing should stay under, such as 6 for a frame's GPU time, or a
   * function of the display's frame interval in milliseconds, called at every judgement:
   * `(interval) => 0.75 * interval`. The interval is measured between calls of `update` on the
   * `now` clock, 1000 / 60 until two have come.
   * @cpu
   */
  readonly budget: number | ((interval: number) => number);
  /**
   * Judges the time between updates when `timing.available` is false, by the budget or 1.25 times
   * the display's interval, whichever is longer. Default none, which keeps the scale.
   */
  readonly fallback?: 'frameInterval';
  /**
   * Returns the next scale, clamped to `range`, in place of the built-in policy: from the scale,
   * the median of nine samples at it, the budget and the display's interval in milliseconds, and
   * what the samples time. Default none.
   * @cpu
   */
  readonly choose?: (sample: ResolutionLevel) => number;
  /** Bounds the scale, lowest first, at most 1. Default [0.5, 1]. */
  readonly range?: readonly [number, number];
  /**
   * Reads the clock that frames arrive on, in milliseconds, to measure the display's interval. A
   * frame's `time` is the program's clock, which it may slow or pause. Default
   * `performance.now()`.
   * @cpu
   */
  readonly now?: () => number;
}

export interface Resolution {
  /**
   * Reports the scale for a target set's `resolution`, the top of `range` until a move or a set.
   * Moves keep it on steps of 0.05 within `range`, unless `choose` makes them. Setting it clamps to
   * `range`, ignores samples of earlier frames and throws a RangeError unless the value is finite.
   */
  scale: number;
  /**
   * Reads the timing's newest sample, if one arrived, and moves `scale` when the samples call for
   * it. Call once a frame, before the targets that read the scale fit.
   */
  update(frame: Frame): void;
}

/** Scales are multiples of 1 / STEPS. */
const STEPS = 20;
/** Samples in the median a move is judged on. */
const WINDOW = 9;
/** Seconds at one scale before a move up. */
const RISE = 1;
/**
 * Seconds for which a scale that ran over budget stays out of reach of moves up. Running over
 * again within twice that doubles it, up to four times.
 */
const HOLD = 10;
/** Fraction of the budget a move aims for. */
const AIM = 0.85;
/** How far the measured interval rises toward a longer frame, per frame. */
const CREEP = 0.002;
/** Milliseconds between frames past which a fallback takes the loop for paused. */
const PAUSE = 250;

/** The middle of three values. */
const middle = (a: number, b: number, c: number) =>
  Math.max(Math.min(a, b), Math.min(Math.max(a, b), c));

const snap = (scale: number) => Math.floor(scale * STEPS + 1e-6) / STEPS;

/**
 * Picks a resolution scale that keeps `timing` under `budget`. It assumes time grows with pixels,
 * the square of the scale, to step close to the budget in one move: down as soon as a median of
 * recent samples runs over, up after a second at one scale with room to spare, at least one step
 * while the median is under 85% of the budget. It judges only samples of frames recorded at the
 * current scale. It measures the display's interval as the middle of the last three, dropping to
 * a shorter one at once and rising slowly toward a longer one, so frames that miss the display
 * keep it near the display's. Without samples, as without `timestamp-query` or a `fallback`, the
 * scale stays where it is: set it after `resolution` to start lower. Throws unless `budget` is finite
 * and above 0, when created or computed, and `range` runs from above 0 up to at most 1.
 *
 * @param timing what to keep under budget, such as a profiler's `frame` or a pass's timer
 * @returns a resolution controller you update every frame and read the scale of
 */
export function resolution(timing: Timing, options: ResolutionOptions): Resolution {
  const { range = [0.5, 1], now = () => performance.now() } = options;
  const [low, high] = range;
  const missing = options.fallback === 'frameInterval' && timing.available === false;
  const intervals = missing ? { count: 0, last: 0, lastFrame: 0 } : undefined;
  const samples = intervals ?? timing;
  let interval = 1000 / 60;
  // The two previous times between frames. A middle of three ignores one early frame in a burst
  const recent = [interval, interval];
  let arrived: number | undefined;
  const measure = () => {
    const clock = now();
    const elapsed = clock - (arrived ?? clock);
    arrived = clock;
    if (!(elapsed > 0) || (intervals && elapsed > PAUSE)) return;
    const typical = middle(elapsed, recent[0], recent[1]);
    interval = typical < interval ? typical : interval + (typical - interval) * CREEP;
    recent[1] = recent[0];
    recent[0] = elapsed;
    if (!intervals) return;
    intervals.count += 1;
    intervals.last = elapsed;
    intervals.lastFrame = latest; // the frame that took so long, before this update's
  };
  const budgetOf = () => {
    const ms = typeof options.budget === 'function' ? options.budget(interval) : options.budget;
    if (!(ms > 0) || !Number.isFinite(ms)) {
      throw new RangeError(`budget must be finite and above 0 milliseconds, got ${ms}.`);
    }
    return intervals ? Math.max(ms, 1.25 * interval) : ms;
  };
  if (
    typeof options.budget !== 'function' &&
    !(options.budget > 0 && Number.isFinite(options.budget))
  ) {
    throw new RangeError(`budget must be finite and above 0 milliseconds, got ${options.budget}.`);
  }
  if (!(low > 0 && high >= low && high <= 1)) {
    throw new RangeError(`range must run from above 0 up to at most 1, got [${low}, ${high}].`);
  }

  const window = new Float64Array(WINDOW);
  const sorted = new Float64Array(WINDOW);

  let scale = high;
  let seen = samples.count;
  let fresh = 0;
  /** The first frame recorded at the current scale. */
  let since = -1;
  /** The latest frame `update` saw, so a scale set between frames applies from the next. */
  let latest = -1;
  let latestTime = 0;
  let movedAt = 0;
  let ceiling = Infinity;
  let heldUntil = -Infinity;
  let holding = HOLD;
  let overAt = -Infinity;

  const clamp = (to: number) => {
    if (!Number.isFinite(to)) throw new RangeError(`scale must be finite, got ${to}.`);
    return Math.min(high, Math.max(low, to));
  };

  const move = (to: number, frame: number, time: number) => {
    scale = clamp(to);
    since = frame;
    movedAt = time;
    fresh = 0;
  };

  return {
    get scale() {
      return scale;
    },

    set scale(value) {
      move(value, latest + 1, latestTime);
      heldUntil = -Infinity;
    },

    update(frame) {
      measure();
      latest = frame.index;
      latestTime = frame.time;
      if (samples.count === seen) return;
      seen = samples.count;
      if (samples.lastFrame < since) return;

      window[fresh % WINDOW] = samples.last!;
      fresh += 1;
      if (fresh < WINDOW) return;

      sorted.set(window);
      sorted.sort();
      const ms = sorted[WINDOW >> 1];
      const budget = budgetOf();
      if (options.choose) {
        const source = intervals ? 'frameInterval' : 'gpu';
        const to = clamp(options.choose({ scale, ms, budget, interval, source }));
        if (to !== scale) move(to, frame.index, frame.time);
        return;
      }

      // Pixels go with the square of the scale. Time that doesn't scale makes this guess move
      // too little down, which the next median corrects, and never too far up
      const ideal = snap(scale * Math.sqrt((AIM * budget) / ms));
      const time = frame.time;

      if (ms > budget) {
        if (scale <= low) return;
        holding = time - overAt < holding * 2 ? Math.min(holding * 2, HOLD * 4) : HOLD;
        overAt = time;
        ceiling = scale;
        heldUntil = time + holding;
        move(Math.min(ideal, snap(scale - 1 / STEPS)), frame.index, time);
        return;
      }

      if (time - movedAt < RISE || scale >= high) return;
      // A GPU lowers its clock under light work, so time at a low scale overstates what a step
      // up costs: a median under the aim steps up at least once
      const up = ms < AIM * budget ? Math.max(ideal, snap(scale + 1 / STEPS)) : ideal;
      const to = time < heldUntil ? Math.min(up, snap(ceiling - 1 / STEPS)) : up;
      if (Math.min(to, high) > scale) move(to, frame.index, time);
    },
  };
}
