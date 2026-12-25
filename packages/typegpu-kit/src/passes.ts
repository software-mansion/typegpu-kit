/**
 * Describes the targets and outputs for passes that draw a scene. A renderer supplies vertex data,
 * data at each pixel and a draw call. The description builds its pipelines to write colour, depth
 * and outputs such as motion vectors. `camera` supplies the camera beneath drawings, and `pipe`
 * supplies fills shared by those pipelines. Passes can draw into the canvas alone, a set of targets
 * or a depth-only shadow map.
 *
 * @module
 * @injects member the camera and fills from `beneath` and `pipe`, for a drawing's kernels per
 * description
 * @binds 0 storage: what is piped in binds what its own `@binds` say
 * @binds 1 uniform: `passes.layer`, the layer drawn, in a pipeline of a description drawn into
 * layers that reads it
 * @binds 1 uniform: `passes.viewport`, the drawn region, in a pipeline that reads it
 * @owns drawing pipelines, a uniform and a bind group per layer with multiple layers,
 * a viewport uniform when read, bindings with shared parts
 * @records One render pass per active layer, with shared bindings when supplied, after a compute
 * pass when a drawing has a `prepare`.
 */
import {
  d,
  std,
  tgpu,
  type IndexFlag,
  type TgpuBuffer,
  type TgpuCommandEncoder,
  type TgpuComputePass,
  type TgpuRenderCommands,
  type TgpuRenderPass,
  type TgpuRenderPipeline,
  type TgpuRoot,
  type UniformFlag,
  type WithBinding,
} from 'typegpu';
import type { Shared, Shareable } from './bindings.ts';
import { reversed, type View } from './cameras.ts';
import { encoderOf, type Frame } from './frames.ts';
import { unfilled, type Inject, type Injectable } from './inject.ts';
import { freeEach } from './owned.ts';
import * as pipelines from './pipelines.ts';
import { opening, untimedFrame, type Timed } from './profiler.ts';
import type { Attachable, SizeSource, Surface } from './targets.ts';
import {
  token,
  normalize,
  type Safe,
  type Input,
  type Layout,
  type TargetHandle,
} from './passPlan.ts';
import { jitter, recordOf, stagesFor, type Written } from './passShaders.ts';
import type { Ordered } from './workgroup.ts';

export { jitter, reversed };

type Struct = d.WgslStruct;
/** A scalar or vector schema of numbers, which an output holds. */
type Held = Ordered;
type Carried<C> = C extends Struct ? d.Infer<C> : undefined;

/** The numeric channel kind an output writes into its attachment. */
export type OutputKind = 'float' | 'uint' | 'sint';
type KindOf<V extends Held> = V extends d.U32 | d.Vec2u | d.Vec3u | d.Vec4u
  ? 'uint'
  : V extends d.I32 | d.Vec2i | d.Vec3i | d.Vec4i
    ? 'sint'
    : 'float';

/**
 * Defines how a pass writes one target, as returned by `output`. Give it to a target in
 * `passes.create` or to a drawing as its `color`. It has no members to read.
 */
export interface Output<in P = unknown, in X = unknown, out K extends OutputKind = OutputKind> {
  /**
   * Carries the pixel and vertex types that the output's `write` and `vary` read. Used only for
   * type checking.
   */
  readonly '~reads'?: (pixel: P, vertex: X) => void;
  /** Carries the numeric kind written by `write`. Used only for type checking. */
  readonly '~kind'?: K;
}

const clearOf = (value: d.InferGPU<Held> | undefined): GPUColor => {
  if (value === undefined) return [0, 0, 0, 0];
  if (typeof value === 'number') return [value, 0, 0, 0];
  return [value[0], value[1], value[2] ?? 0, value[3] ?? 0];
};

function unwrittenOf<V extends Held>(schema: V, clear: d.InferGPU<V> | undefined) {
  const make = schema as unknown as (value?: d.InferGPU<V>) => d.InferGPU<V>;
  const unwritten = () => {
    'use gpu';
    if (clear === undefined) return make();
    return make(clear);
  };
  return unwritten;
}

/**
 * Defines how a pass writes one target from renderer data. `write` takes the renderer's data at
 * a pixel, and its parameter type declares the fields it needs. For vertex data, supply `varyings` and
 * `vary`. `vary` runs per vertex, and its interpolated result reaches `write`. With `previous:
 * true`, `vary` also receives the previous frame's vertex. Throws if `vary` has no `varyings`
 * schema, `previous` has no `vary`, or `vary` takes two parameters without `previous: true`.
 *
 * @param schema what the target holds per pixel, such as `d.vec2f` for an `rg16float` target
 * @param spec `write`, which gives the value at a pixel, and what it clears to and carries from the
 * vertex
 * @returns an output to give a target in `passes.create`
 */
export function output<
  V extends Held,
  P = unknown,
  X = unknown,
  C extends Struct | undefined = undefined,
>(
  schema: V,
  spec: {
    /**
     * Sets the value where nothing drew, as a value of `schema`. A drawing's `color` writes into
     * the description's `color` target, which uses the plan's `clearColor` instead. Default
     * zero.
     */
    readonly clear?: d.InferGPU<V>;
    /**
     * Blends drawings over each other in the target, unless the plan gives the target its own
     * `blend`. A drawing's `color` uses the drawing's `blend` instead. The target's format must
     * support blending, and a colour blend that reads source alpha needs a `schema` of four
     * components. Default none, so the last drawing at a pixel replaces the others.
     */
    readonly blend?: GPUBlendState;
    readonly varyings?: C;
    readonly vary?: (current: X, previous: X) => Carried<C>;
    /**
     * Passes the previous frame's vertex as the second argument to `vary`. Without it, the second
     * argument is zero. This must be explicit because `tgpu.fn` and `pipe` hide the parameters of
     * `vary`. Default `false`.
     */
    readonly previous?: boolean;
    readonly write: (pixel: P, carried: Carried<C>) => d.Infer<V>;
  },
): Output<P, X, KindOf<V>> {
  if (spec.vary && !spec.varyings) {
    throw new Error('passes.output requires the `varyings` struct returned by `vary`.');
  }
  if (spec.previous && !spec.vary) {
    throw new Error('passes.output requires `vary` when `previous` is true.');
  }
  if (!spec.previous && (spec.vary?.length ?? 0) >= 2) {
    throw new Error(
      "passes.output: this `vary` takes a second parameter; say `previous: true` to give it last frame's vertex.",
    );
  }

  const made: Written & Output<P, X, KindOf<V>> = {
    schema,
    clear: clearOf(spec.clear),
    blend: spec.blend,
    unwritten: unwrittenOf(schema, spec.clear),
    varyings: spec.varyings,
    previous: spec.previous ?? false,
    vary: spec.vary,
    write: spec.write,
  };
  return made;
}

/** Writes the pixel's `color` unchanged as a renderer's `color` output. */
export const shaded: Output<{ readonly color: d.v4f }, unknown, 'float'> = /* @__PURE__ */ output(
  d.vec4f,
  {
    write: (pixel: { readonly color: d.v4f }) => {
      'use gpu';
      return d.vec4f(pixel.color);
    },
  },
);
/**
 * Describes a vertex of the full-screen triangle and its UV coordinates measured from the top
 * left.
 */
export const ScreenVertex = /* @__PURE__ */ d.struct({ position: d.vec4f, uv: d.vec2f });

/**
 * Provides `Vertex` and `at` for a renderer that covers the screen with one triangle at depth 0.
 * Draw it with `draw(3)`. Use `{ ...passes.fullScreen, pixelOf, color, draw }`.
 */
export const fullScreen = {
  Vertex: ScreenVertex,
  at: (vertexIndex: number, _instanceIndex: number) => {
    'use gpu';
    const x = std.select(d.f32(-1), d.f32(3), vertexIndex === 1);
    const y = std.select(d.f32(-1), d.f32(3), vertexIndex === 2);
    return ScreenVertex({
      position: d.vec4f(x, y, 0, 1),
      uv: d.vec2f(x * 0.5 + 0.5, 0.5 - y * 0.5),
    });
  },
};

/**
 * Holds the layer that a pass of a layered description draws into, from 0, in every pipeline the
 * description builds. Reads 0 in pipelines of other descriptions. `cameras.layered` reads it to
 * pick the layer's view, and per-layer data of your own can too.
 */
export const layer = /* @__PURE__ */ tgpu.accessor(d.u32, 0);

/** This schema holds the size in pixels of the region a pass draws and its pixels per point. */
export const Region = /* @__PURE__ */ d.struct({
  /** Holds the width and height of the drawn region in pixels. */
  size: d.vec2f,
  /**
   * Holds the surface or region's pixels per point. Default 1.
   */
  pixelRatio: d.f32,
});

/**
 * Holds the region the pass draws into, in every pipeline and kernel a description builds. Each
 * description writes it as a pass begins, when the region has changed. Drawings that size things
 * in pixels or points read it, such as lines and screen text.
 */
export const viewport = /* @__PURE__ */ tgpu.accessor(
  Region,
  /* @__PURE__ */ unfilled(
    'the `passes.viewport`',
    'scene',
    'the `passes.create` description the pipeline draws into',
  ),
);

/**
 * Holds the samples per pixel of the description that builds a pipeline, 1 outside descriptions. A
 * drawing that turns coverage into samples with `alphaToCoverage` can cut its edges itself where
 * there is one sample.
 */
export const sampleCount = /* @__PURE__ */ tgpu.slot(1);

/**
 * Holds whether the description that builds a pipeline draws into depth alone, such as a shadow
 * map, false outside descriptions. A drawing can leave out there what shows only in colour, such
 * as an antialiased fringe.
 */
export const depthOnly = /* @__PURE__ */ tgpu.slot(false);

/**
 * Holds how many layers the description of a pipeline draws, 1 outside layered descriptions.
 * `cameras.layered` checks its count against it.
 *
 * @hidden
 */
export const layerCount = /* @__PURE__ */ tgpu.slot(1);

const Layering = /* @__PURE__ */ tgpu
  .bindGroupLayout({ layer: { uniform: d.u32 } })
  .$name('layering');
const layered = /* @__PURE__ */ tgpu
  .fn(
    [],
    d.u32,
  )(() => Layering.$.layer)
  .$name('layered');

export type Write = Output<never, never>;
export type Screen = Pick<Surface, 'format' | 'view'> & SizeSource;
export type ColorAttachment = TargetHandle & Attachable;
export type DepthAttachment = TargetHandle & Attachable;
export type AttachmentRef = ColorAttachment | DepthAttachment | Screen;
/** Attach targets in draw order, with the primary color first. Use `depthTest` for read-only depth. */
export type Plan = (
  | {
      /** Attaches a depth or depth-stencil target for reading and writing. Default none. */
      readonly depth?: DepthAttachment;
      /** Attaches a persistent depth target for depth testing only, never written or cleared. Default none. */
      readonly depthTest?: never;
    }
  | {
      /** Attaches a depth or depth-stencil target for reading and writing. Default none. */
      readonly depth?: never;
      /** Attaches a persistent depth target for depth testing only, never written or cleared. Default none. */
      readonly depthTest: DepthAttachment;
    }
) & {
  /** Attaches the primary colour target or surface that each drawing's `color` writes into. Default none. */
  readonly color?: ColorAttachment | Screen;
  /** Resolves a multisampled `color` target into this persistent single-sample target or surface. Default none. */
  readonly resolve?: ColorAttachment | Screen;
  /** Sets the clear colour for `color` when cleared. Default `[0, 0, 0, 0]`. */
  readonly clearColor?: readonly [number, number, number, number] | GPUColor;
  /**
   * Attaches additional colour targets keyed by output name, with optional `write`, `resolve`,
   * `blend` and `clearColor` per target. `blend` and `clearColor` default to those of `write`.
   * Default none.
   */
  readonly outputs?: Readonly<
    Record<
      string,
      {
        readonly target: ColorAttachment;
        readonly write?: Write;
        readonly resolve?: ColorAttachment | Screen;
        readonly blend?: GPUBlendState;
        readonly clearColor?: readonly [number, number, number, number] | GPUColor;
      }
    >
  >;
  /**
   * Shares sampled targets, binding parts or modules such as `ao` across every pipeline in this
   * pass and binds their group as the pass begins. Default none.
   */
  readonly shared?: readonly Shareable[] | Shared;
  /** Supplies the camera injected beneath drawings and defaults `reversed` from `camera.reversed`. Default none. */
  readonly camera?: View;
  /**
   * Shifts clip positions before rasterization without affecting vertex outputs such as motion
   * vectors, typically `aa.jitter`. Default none.
   * @gpu
   */
  readonly jitter?: (p: d.v4f) => d.v4f;
  /**
   * Uses reversed depth (`greater` compare and clear to `0`). Defaults to `camera.reversed` when a
   * camera is supplied, otherwise `false`.
   */
  readonly reversed?: boolean;
  /** Overrides the depth comparison function. Default `greater` when `reversed`, otherwise `less`. */
  readonly depthCompare?: GPUCompareFunction;
  /** Overrides the depth clear value. Default `0` when `reversed`, otherwise `1`. */
  readonly depthClear?: number;
  /** Sets the stencil clear value for depth-stencil attachments. Default `0`. */
  readonly stencilClear?: number;
  /** Applies depth bias to both rasterized and fragment-written depth, such as for shadow maps. Default none. */
  readonly bias?: { readonly constant?: number; readonly slope?: number };
  /** Labels render passes in GPU captures. Layered passes append the layer index. Default none. */
  readonly label?: string;
  /**
   * Skips `record` while it returns `false`. Default always enabled.
   * @cpu
   */
  readonly enabled?: () => boolean;
  /**
   * Selects which layers `record` draws on a layered description, skipping inactive layers. Default
   * every layer active.
   * @cpu
   */
  readonly active?: (layer: number) => boolean;
};
type Channel<F> = GPUTextureFormat extends F
  ? d.Vec4f
  : F extends `${string}uint`
    ? d.Vec4u
    : F extends `${string}sint`
      ? d.Vec4i
      : d.Vec4f;
type Extras<A> = A extends { readonly outputs: infer O } ? O : {};
/** The fragment output schemas for a native pipeline using this plan. */
export type Out<A> = (A extends { readonly color: { readonly format: infer F } }
  ? { readonly color: Channel<F> }
  : {}) & {
  readonly [K in keyof Extras<A>]: Extras<A>[K] extends {
    readonly target: { readonly format: infer F };
  }
    ? Channel<F>
    : never;
};
type Writers<A> = {
  readonly [K in keyof Extras<A>]: Extras<A>[K] extends { readonly write: infer W } ? W : undefined;
};
type Writes = Readonly<Record<string, Write | undefined>>;

/** Identifies one extra attachment by identity across derived views. */
export interface OutputRef<K extends string = string> {
  readonly [token]: K;
}
type Tokens<A> = { readonly [K in keyof Extras<A> & string]: OutputRef<K> };
type PipelineState = {
  readonly multisample?: GPUMultisampleState;
  readonly depthStencil?: GPUDepthStencilState;
};
type Native<A> = Plan extends A
  ? {
      readonly out?: Readonly<Record<string, d.Vec4f | d.Vec4u | d.Vec4i>>;
      readonly state: PipelineState & {
        readonly targets?: Readonly<Record<string, GPUColorTargetState>>;
      };
    }
  : {
      readonly state: PipelineState &
        (keyof Out<A> extends never
          ? {}
          : { readonly targets: { readonly [K in keyof Out<A>]: GPUColorTargetState } });
    } & (keyof Out<A> extends never ? {} : { readonly out: Out<A> });
type Lacks<O, P, X, K> =
  O extends Output<infer NP, infer NX>
    ? [P] extends [NP]
      ? [X] extends [NX]
        ? never
        : K
      : K
    : never;
type Needs<O> =
  O extends Output<infer NP, infer NX> ? { readonly pixel: NP; readonly vertex: NX } : never;
/** The targets of `W` whose outputs read a field that pixel `P` or vertex `X` lacks. */
type Unfed<W, P, X> = { [K in keyof W]-?: Lacks<W[K], P, X, K> }[keyof W] & string;

/**
 * Checks a drawing with pixel `P` and vertex `X` against a description's outputs. Adds nothing
 * when it can write them all. Otherwise it requires a property named for each target the drawing
 * cannot write, so the error names the target and the pixel and vertex fields its output reads.
 * A description typed without its targets checks nothing.
 */
export type Fits<W, P, X> = string extends keyof W
  ? unknown
  : [Unfed<W, P, X>] extends [never]
    ? unknown
    : { readonly [K in Unfed<W, P, X> as `target '${K}' needs`]: Needs<W[K]> };

type VertexStruct = d.WgslStruct<{ position: d.Vec4f }>;

/** Describes one renderer pipeline whose stages a pass description builds. */
export interface Shaders<V extends VertexStruct = VertexStruct, P = never> {
  /** Labels the pipelines in GPU captures. Default none. */
  readonly label?: string;
  /** Defines a vertex with its `position` in clip space and data carried to pixels. */
  readonly Vertex: V;
  /** Computes the vertex for a vertex and instance index, as a `'use gpu'` function. */
  readonly at: (vertexIndex: number, instanceIndex: number) => d.Infer<V>;
  /**
   * Computes data at a pixel from the interpolated vertex. `position` is the pixel position.
   * Required for descriptions that write colour or outputs, and for `depthOf` and `sampleMask`.
   */
  readonly pixelOf?: (vertex: d.Infer<V>) => P;
  /**
   * Supplies the output for the target marked `color`. Required when the description has
   * one.
   */
  readonly color?: Output<P, d.Infer<V>>;
  /** Sets blending for the `color` target. Default none. */
  readonly blend?: GPUBlendState;

  /** Blends premultiplied colour over earlier drawings without writing depth. Default false. */
  readonly translucent?: boolean;
  /**
   * Selects the channels written to the `color` target. With `0`, writes no output target, for a
   * pass of depth alone. The `color` output still runs for alpha to coverage. Default every channel.
   */
  readonly writeMask?: GPUColorWriteFlags;
  /**
   * Controls depth testing and writing when the description has a depth target. Default `{
   * depthWriteEnabled: true }` with the description's `depthCompare` and bias. Against a target
   * marked `depthTest`, the default writes no depth, and depth or stencil writes throw.
   */
  readonly depthStencil?: Omit<GPUDepthStencilState, 'format'>;
  /**
   * Computes pixel depth from the pixel's data instead of using rasterised depth, such as the depth of
   * a point shown by an impostor. The description adds its depth bias. A description without a
   * depth target leaves it out. A depth-only drawing without this function or `cutout` has no
   * fragment stage.
   */
  readonly depthOf?: (pixel: P) => number;
  /**
   * Returns true where the pixel is cut out of the shape, such as where a sprite's texture is
   * clear. Every description discards those pixels before `pixelOf`. Into depth alone, such as
   * a shadow map, it runs without `pixelOf` unless `depthOf` needs the pixel, so a cut-out
   * shape casts its shadow without the fills its shading reads. Default none.
   */
  readonly cutout?: (vertex: d.Infer<V>) => boolean;
  /**
   * Computes the same vertex `position` in every pipeline built from this vertex. Allows later
   * passes to test earlier depth with `equal`. Default false.
   */
  readonly invariant?: boolean;
  /**
   * Carries these vertex fields to pixels without interpolation. All vertices of a primitive use
   * the same value. Integer fields always use flat interpolation. Default none.
   */
  readonly flat?: readonly (Exclude<keyof d.Infer<V>, 'position'> & string)[];
  /**
   * Interpolates these vertex fields linearly in screen space, without perspective correction,
   * such as a distance measured across a shape extruded on screen. Default none.
   */
  readonly linear?: readonly (Exclude<keyof d.Infer<V>, 'position'> & string)[];
  /**
   * Sets the primitive state, such as the topology and culling. Default a triangle list without
   * culling.
   */
  readonly primitive?: GPUPrimitiveState;
  /**
   * Uses the alpha of the `color` output to select the covered samples in a multisampled target.
   * Default false.
   */
  readonly alphaToCoverage?: boolean;
  /**
   * Returns the samples a pixel writes in a multisampled target, bit `i` for sample `i`, such as
   * the share of a pixel one drawing hands to another. Requires `pixelOf`. A drawing takes this
   * or `alphaToCoverage`, not both, so fold its coverage into the mask. Default every sample.
   */
  readonly sampleMask?: (vertex: d.Infer<V>, pixel: P) => number;
}

/**
 * Describes one pipeline and draw call for `scene.add(system.drawing)`. Holds no pipeline. Each
 * description it is added to builds a pipeline for its own targets, jitter, sample count and
 * fills.
 */
export interface Drawing<V extends VertexStruct = VertexStruct, P = never> extends Shaders<V, P> {
  /**
   * Fills shader accessors over the fills given to the description's `beneath` and under those
   * piped into it, which take precedence.
   */
  inject?(): Inject;
  /** Supplies an index buffer bound to each pipeline built for this drawing. */
  readonly indices?: TgpuBuffer<d.BaseData> & IndexFlag;
  /**
   * Records a draw into the pass, on which the description has set the pipeline it built. That
   * pipeline binds `indices` if supplied. `drawIndexed` throws without an index buffer. A group
   * the drawing sets with `pass.setBindGroup` stays for later drawings in the pass that read its
   * layout, so give such a layout to one drawing.
   */
  draw(pass: TgpuRenderCommands): void;
  /**
   * Compiles resources besides the render pipeline, such as kernels. The description's `initAsync`
   * awaits it.
   */
  initAsync?(compile?: pipelines.Compile): Promise<void>;
}

/**
 * Builds several pipelines or resources for each description, such as a list of visible objects.
 * Each description calls `build` with itself. The drawing creates its pipelines through
 * `into.pipeline`.
 */
export interface Compound<P = never, X = never> {
  /**
   * Carries the pixel and vertex types that description outputs read. Used only for type
   * checking.
   */
  readonly '~fed'?: (pixel: P, vertex: X) => void;
  /**
   * Builds the pipelines and resources for one description, which calls it when the drawing is
   * added.
   */
  build(into: Into): Built;
}

export type Drawable<V extends VertexStruct = VertexStruct, P = never> =
  | Drawing<V, P>
  | Compound<P, d.Infer<V>>;

/** Accepts any drawing, for a function that takes one without naming its vertex and pixel. */
// oxlint-disable-next-line typescript/no-explicit-any -- the vertex and pixel types vary both ways
export type AnyDrawing = Drawable<any, any>;

/**
 * Returns `spec` unchanged, inferring its vertex and pixel types, so a drawing written as a value
 * needs no annotations on `at`, `pixelOf` and `draw`.
 *
 * @param spec the drawing, as `add` takes it
 * @returns the same drawing, typed by its vertex and pixel
 */
export const drawing = <V extends VertexStruct, P>(spec: Drawing<V, P>): Drawing<V, P> => spec;

/** Provides a drawing built for one description. */
export interface Drawn extends Disposable {
  /**
   * Records the compute work the drawing reads, such as culling, into a compute pass you opened.
   * `record` does so before its pass. Call it yourself before a pass you open with `begin` or on
   * the encoder, or leave it out to draw what the last one found.
   */
  prepare?(pass: TgpuComputePass): void;
  /** Records the drawing into a pass returned by the description's `begin`. */
  draw(pass: TgpuRenderCommands): void;
  /** Compiles the drawing's pipelines. The description's `initAsync` also compiles them. */
  initAsync(compile?: pipelines.Compile): Promise<void>;
  /**
   * Removes the drawing from the description and frees resources built for it. The description
   * stops compiling it.
   */
  destroy(): void;
}

/**
 * Returns the drawing and compilation methods built by a compound drawing, with a method to free
 * its resources, such as a list of visible objects.
 */
export interface Built {
  /**
   * Records the compute work the drawing reads, such as culling or sorting, into the compute pass
   * that `record` opens before its render pass for every drawing it draws.
   */
  prepare?(pass: TgpuComputePass): void;
  /**
   * Records the drawing into a pass. `layer` is the layer the pass draws into, 0 without layers,
   * for per-layer work such as a visible list for each.
   */
  draw(pass: TgpuRenderCommands, layer: number): void;
  initAsync(compile?: pipelines.Compile): Promise<void>;
  destroy?(): void;
}

/**
 * What a description promises a drawing: its targets and outputs, the fills its pipelines take,
 * and the methods that build pipelines for it. A compound drawing's `build` receives one.
 */

export type Into<A = Plan, W = Writes> = Native<A> & DrawingPass<A, W>;
interface DrawingPass<A, W> extends Injectable {
  /** Identifies this pass's extra outputs for `without` and `instead`. */
  readonly outputs: Plan extends A ? Readonly<Record<string, OutputRef>> : Tokens<A>;
  /** Reports the depth target format, or undefined without a depth target. */
  readonly depthFormat: GPUTextureFormat | undefined;
  /** Reports whether the description writes only depth, as a shadow map does. */
  readonly depthOnly: boolean;
  /** Reports the depth comparison drawings use unless their `depthStencil` overrides it. */
  readonly depthCompare: GPUCompareFunction;
  /** Reports whether the description uses reversed depth. */
  readonly reversed: boolean;
  /** Reports the number of samples per pixel for every target. */
  readonly samples: number;
  /** Reports the live pixel dimensions of the pass targets. */
  readonly region: SizeSource;
  /**
   * Reports whether this description draws in the current frame, from `enabled`. Compound drawings
   * skip work such as culling when false.
   */
  readonly enabled: boolean;
  /**
   * Reports whether layer `layer` draws in the current frame, from `active`. Compound drawings
   * prepare only the layers that draw, as an instances renderer culls only those.
   */
  active(layer: number): boolean;
  /**
   * Reports how many layers `record` draws, one pass each: the `layers` of the targets it draws
   * into, or 1.
   * Compound drawings keep per-layer work, such as a visible list for each layer, when they build,
   * and their `draw` receives the layer of the pass.
   */
  readonly layers: number;
  /**
   * Fills shader accessors for kernels built by a drawing for this description: the camera and
   * fills given to `beneath`, then the piped fills.
   */
  inject(): Inject;
  /**
   * Builds a pipeline for `drawing` that writes every described output and returns its draw
   * methods. If the drawing cannot supply the fields an output reads, type checking fails with
   * that target's name and those fields. Use `without` to leave it out or `instead` to replace
   * it.
   */
  add<V extends VertexStruct, P>(drawing: Drawing<V, P> & Fits<W, P, d.Infer<V>>): Drawn;
  add<P, X>(drawing: Compound<P, X> & Fits<W, P, X>): Drawn;
  /**
   * Builds a pipeline from `drawing` using `from` and the description's piped fills. `from`
   * defaults to the root with the fills given to `beneath`. Compound drawings use this method, and
   * their `initAsync` compiles the resulting pipelines.
   */
  pipeline<V extends VertexStruct, P>(
    drawing: Shaders<V, P>,
    from?: WithBinding,
  ): TgpuRenderPipeline;

  /** Omits these writers from generated drawings. Native pipelines keep all attachments. */
  without<K extends keyof W & string>(...refs: OutputRef<K>[]): Description<A, Omit<W, K>>;
  /** Replaces a writer for generated drawings on this view. */
  instead<K extends keyof W & string, V extends Write>(
    ref: OutputRef<K>,
    write: V,
  ): Description<A, Omit<W, K> & Record<K, V>>;
}
type Clearable<A> = Plan extends A
  ? AttachmentRef
  : | ('color' extends keyof A
        ? A extends { readonly color?: infer C }
          ? Extract<C, AttachmentRef>
          : never
        : never)
    | ('depth' extends keyof A
        ? A extends { readonly depth?: infer D }
          ? Extract<D, AttachmentRef>
          : never
        : never)
    | {
        [K in keyof Extras<A>]: Extras<A>[K] extends {
          readonly target: infer T extends AttachmentRef;
        }
          ? T
          : never;
      }[keyof Extras<A>];

export type Description<A = Plan, W = Writes> = Into<A, W> & Recording<A, W>;
interface Recording<A, W> extends Disposable {
  /**
   * Adds `fill` after existing fills and returns a description of the same passes. Piped fills
   * take precedence over a drawing's own. For example, `passes.create(root, …).pipe(fill)`
   * overrides a drawing's fills; pass `camera: view` in the plan for the pass's camera.
   */
  pipe(fill: Inject): Description<A, W>;
  /**
   * Adds `fill` after the fills given to earlier `beneath` calls and returns a description of the
   * same passes. A drawing's own fills take precedence over these, and piped fills over both, so
   * `beneath` supplies defaults such as a lighting. A compound drawing that passes its own `from`
   * to `pipeline` gets them by starting `from` with `inject()`.
   */
  beneath(fill: Inject): Description<A, W>;
  /**
   * Compiles every pipeline built for this description and the resources required by each added
   * drawing, including drawings added while it compiles.
   */
  initAsync(compile?: pipelines.Compile): Promise<void>;
  /**
   * Destroys drawings added to this description or descriptions derived with `pipe`, `without` and
   * `instead`. Frees resources that compound drawings built for them, such as lists of visible
   * objects. Keeps the caller's targets alive. When a drawing throws, destroys the rest, then
   * throws its error, or an `AggregateError` of all of them with the first one's message.
   */
  destroy(): void;
  /**
   * Begins a render pass on the targets using the frame encoder. Clears each target it writes to
   * its output's `clear`. With `clear: false`, preserves target contents. With a list, clears those
   * targets and preserves the rest. Never clears a target marked `depthTest`, and throws
   * when a list names one. Throws when preserving a transient target, because each pass discards
   * its contents. Sets a viewport and scissor for targets drawn below full resolution, and the
   * `shared` group when the description has one. Descriptions without a surface also accept an
   * encoder directly.
   */
  begin(frame: Frame | TgpuCommandEncoder, options?: BeginOptions<Clearable<A>>): TgpuRenderPass;
  /**
   * Calls `prepare` on the drawings that have it, in one compute pass, then begins a pass, draws
   * them in order and ends it. Times cover both passes. Reuse the list to avoid allocating each
   * frame. Call `begin` yourself when you need to choose drawings per frame. Records nothing while
   * `enabled` is false.
   */
  record(
    frame: Frame | TgpuCommandEncoder,
    drawn: Drawn | readonly Drawn[],
    options?: BeginOptions<Clearable<A>>,
  ): void;
}

/** Configures the pass started by `begin` or `record`. */
export interface BeginOptions<C extends AttachmentRef = AttachmentRef> extends Timed {
  /**
   * Selects targets to clear. Use true for every target the pass writes, false to preserve all, or
   * a list of attachment handles to clear. A list that names a target marked `depthTest` throws.
   * Default `true`.
   */
  readonly clear?: boolean | readonly C[];
  /**
   * Draws into this layer of a description drawn into layers. `begin` requires it there unless
   * there is one layer, and `record` without it records a pass for every layer. Default none.
   */
  readonly layer?: number;
}

const BEGIN: BeginOptions = /* @__PURE__ */ Object.freeze({});
const drawInto = (begun: TgpuRenderPass, drawn: Drawn | readonly Drawn[]) => {
  if ('draw' in drawn) drawn.draw(begun);
  else for (const each of drawn) each.draw(begun);
  begun.end();
};

/** Records the compute work of `drawn` before their pass, and returns whether there was any. */
const prepare = (
  target: Frame | TgpuCommandEncoder,
  drawn: Drawn | readonly Drawn[],
  timestampWrites: Timed['timestampWrites'],
) => {
  let pass: TgpuComputePass | undefined;
  for (const each of 'draw' in drawn ? [drawn] : drawn) {
    if (!each.prepare) continue;
    pass ??= encoderOf(target).beginComputePass({
      label: 'prepare',
      ...(timestampWrites && { timestampWrites: opening(timestampWrites, true, false) }),
    });
    each.prepare(pass);
  }
  pass?.end();
  return pass !== undefined;
};

const UNLAYERED =
  'passes: a layered description begins one layer at a time, `begin(frame, { layer })`; `record` draws them all.';

const identity: Inject = (cfg) => cfg;
function setup(layout: Layout) {
  const { root, region: drawn, samples, layers, shared, plan } = layout;
  const measure = (into: Float32Array) => {
    into[0] = drawn.width;
    into[1] = drawn.height;
    into[2] = drawn.pixelRatio ?? 1;
  };
  const held = new Set<() => void>();

  // Allocate only when a shader reads the viewport.
  let region: (TgpuBuffer<typeof Region> & UniformFlag) | undefined;
  const measured = new Float32Array(4);
  const written = new Float32Array(4);
  const write = (into: TgpuBuffer<typeof Region>) => {
    written.set(measured);
    into.write(written.buffer);
  };
  const place = () => {
    if (!region) return;
    measure(measured);
    if (measured[0] !== written[0] || measured[1] !== written[1] || measured[2] !== written[2]) {
      write(region);
    }
  };
  const regionOf = () => {
    if (!region) {
      const made = root.createBuffer(Region).$usage('uniform').$name('viewport');
      // A pipeline built inside a pass reads the region before the next `begin` places it
      measure(measured);
      write(made);
      region = made;
    }
    return region.as('uniform');
  };

  const groups =
    layers > 1
      ? Array.from({ length: layers }, (_, at) =>
          root.createBindGroup(Layering, { layer: root.createBuffer(d.u32, at).$usage('uniform') }),
        )
      : undefined;
  const begun = new WeakMap<object, number>();
  const sharing = shared?.inject() ?? identity;
  const owned: Inject = (cfg) =>
    sharing(cfg)
      .with(viewport, regionOf)
      .with(sampleCount, samples)
      .with(depthOnly, !layout.attachments.length)
      .with(layerCount, layers)
      .with(layer, groups ? layered : 0)
      .with(reversed, layout.reversed);
  const open: Layout['open'] = (target, clear, at, timestampWrites) => {
    const pass = layout.open(target, clear, at, timestampWrites);
    place();
    if (groups) {
      pass.setBindGroup(Layering, groups[at]);
      begun.set(pass, at);
    }
    return pass;
  };
  return {
    ...layout,
    held,
    begun,
    open,
    owned,
    warming: new Set<pipelines.Warmable>(),
    enabled: plan.enabled ?? (() => true),
    active: plan.active ?? (() => true),
  };
}

function describe(
  layout: ReturnType<typeof setup>,
  beneath: Inject,
  pipe: Inject,
  left: ReadonlySet<string>,
  replaced: ReadonlyMap<string, Written>,
): Description {
  const { root, samples, layers, warming, held, open, refs, writers } = layout;
  const stagesOf = stagesFor(layout, left, replaced);
  // A derived view may replace the plan jitter. Attachment and depth fills stay fixed.
  const fill: Inject = (cfg) =>
    layout.owned(pipe(layout.plan.jitter ? cfg.with(jitter, layout.plan.jitter) : cfg));
  const keyOf = (ref: OutputRef) => {
    const key = ref?.[token];
    if (!Object.hasOwn(refs, key) || refs[key] !== ref)
      throw new Error('passes: unknown output reference from another pass.');
    return key;
  };
  function requireWriters() {
    for (const key of Object.keys(writers))
      if (!left.has(key) && !writers[key] && !replaced.has(key))
        throw new Error(`passes: output '${key}' needs a write for generated drawings.`);
  }
  const pipeline = <V extends VertexStruct, P>(
    shaders: Shaders<V, P>,
    from: WithBinding = root.pipe(beneath),
  ): TgpuRenderPipeline => {
    requireWriters();
    const made = from.pipe(fill).createRenderPipeline(stagesOf(shaders));
    return shaders.label === undefined ? made : made.$name(shaders.label);
  };
  const track = (built: Built): Drawn => {
    const warm = { initAsync: built.initAsync.bind(built) };
    warming.add(warm);
    const destroy = () => {
      if (!held.delete(destroy)) return;
      warming.delete(warm);
      built.destroy?.();
    };
    held.add(destroy);

    return {
      ...(built.prepare && { prepare: (into) => built.prepare!(into) }),
      draw(into) {
        if (layers > 1 && into.resourceType === 'render-bundle-encoder') {
          throw new Error(
            `passes: a render bundle can't draw into a description with ${layers} layers, because each layer's pass binds its index. Draw into the passes that \`record\` or \`begin\` opens.`,
          );
        }
        built.draw(into, layout.begun.get(into) ?? 0);
      },
      initAsync: (compile = pipelines.compile) => built.initAsync(compile),
      destroy,
      [Symbol.dispose]: destroy,
    };
  };

  const release = () => freeEach([...held]);

  const pass: Description = {
    outputs: refs,
    ...(layout.out && { out: layout.out }),
    state: layout.state,
    depthFormat: layout.depth?.format,
    depthOnly: !layout.attachments.length,
    depthCompare: layout.depthCompare,
    reversed: layout.reversed,
    samples,
    region: layout.region,

    get enabled() {
      return layout.enabled();
    },

    active: (at) => layout.active(at),

    layers,

    inject: () => (cfg) => fill(beneath(cfg)),
    pipe(next) {
      return describe(layout, beneath, (cfg) => next(pipe(cfg)), left, replaced);
    },
    beneath(next) {
      return describe(layout, (cfg) => next(beneath(cfg)), pipe, left, replaced);
    },
    add(item: Drawable<VertexStruct, unknown>): Drawn {
      if ('build' in item) {
        requireWriters();
        return track(item.build(pass));
      }

      const under = root.pipe(beneath);
      const made = pipeline(item, item.inject ? under.pipe(item.inject()) : under);
      const bound = item.indices ? made.withIndexBuffer(item.indices) : made;

      return track({
        draw: (into) => {
          into.setPipeline(bound);
          item.draw(into);
        },
        initAsync: async (compile = pipelines.compile) => {
          const own = item.initAsync?.bind(item);
          await compile(own ? [made, { initAsync: own }] : [made]);
        },
      });
    },

    pipeline,

    without(...removed) {
      return describe(layout, beneath, pipe, new Set([...left, ...removed.map(keyOf)]), replaced);
    },
    instead(ref, write) {
      const key = keyOf(ref);
      const omit = new Set(left);
      omit.delete(key);
      return describe(layout, beneath, pipe, omit, new Map(replaced).set(key, recordOf(write)));
    },
    async initAsync(compile = pipelines.compile) {
      const done = new Set<pipelines.Warmable>();
      for (
        let batch = [...warming];
        batch.length;
        batch = [...warming].filter((item) => !done.has(item))
      ) {
        for (const item of batch) done.add(item);
        await compile(batch);
      }
    },
    destroy: release,
    [Symbol.dispose]: release,

    begin(target, options = BEGIN) {
      const { clear = true, timestampWrites, layer: at } = options;
      if (layers > 1 && at === undefined) throw new Error(UNLAYERED);
      return open(target, clear, at ?? 0, timestampWrites);
    },

    record(target, drawn, options = BEGIN) {
      if (!layout.enabled()) return;
      const { clear = true, timestampWrites, layer: only } = options;

      // One pass per active layer, timed from the start of the first to the end of the last
      let first = only ?? -1;
      let last = first;
      if (only === undefined) {
        for (let at = 0; at < layers; at++) {
          if (!layout.active(at)) continue;
          if (first < 0) first = at;
          last = at;
        }
      }
      if (last < 0) {
        if (timestampWrites) untimedFrame(target, timestampWrites);
        return;
      }
      const prepared = prepare(target, drawn, timestampWrites);
      for (let at = first; at <= last; at++) {
        if (only === undefined && !layout.active(at)) continue;
        const timed =
          timestampWrites && opening(timestampWrites, at === first && !prepared, at === last);
        drawInto(open(target, clear, at, timed), drawn);
      }
    },
  } as Description;

  return pass;
}

/**
 * Describes the attachments and shader fills for a render pass.
 *
 * @param plan the attachments, outputs and settings for the pass
 * @returns a pass description you add drawings to and destroy
 */
export function create<const A extends Input>(
  root: TgpuRoot,
  plan: Safe<A, Plan>,
): Description<A, Writers<A>> {
  const layout = setup(normalize(root, plan as Plan));
  return describe(
    layout,
    layout.plan.camera?.inject() ?? identity,
    identity,
    new Set(),
    new Map(),
  ) as unknown as Description<A, Writers<A>>;
}
