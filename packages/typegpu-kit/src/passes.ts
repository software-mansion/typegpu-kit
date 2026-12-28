/**
 * Describes render passes that draw a scene. A pass is its targets, the fills you pipe in and the
 * drawings you add. A drawing supplies vertices, a colour at each pixel and a draw call, and
 * the pass builds the pipeline that writes that colour, depth, motion and any other outputs, so
 * one drawing goes into a lit pass, a prepass and a shadow map.
 *
 * @module
 * @injects member the camera, then what was piped in, for the pipelines and kernels of its drawings
 * @binds 0 storage: what fills a pass binds what its own `@binds` say
 * @binds 1 uniform: `passes.layer`, the layer drawn, in a pipeline of a pass into layers that
 * reads it
 * @binds 1 uniform: `passes.viewport`, the drawn region, in a pipeline that reads it
 * @owns drawing pipelines, a uniform and a bind group per layer with several layers, a viewport
 * uniform when read, bindings with shared parts
 * @records one render pass per active layer, with the shared group bound when there is one, after a
 * compute pass when a drawing has a `prepare`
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
} from 'typegpu';
import * as bindings from './bindings.ts';
import { reversed, type View } from './cameras.ts';
import { encoderOf, type Frame } from './frames.ts';
import { unfilled, type Inject, type Injectable } from './inject.ts';
import { freeEach } from './owned.ts';
import { stagesOf, type Channel } from './passShaders.ts';
import * as pipelines from './pipelines.ts';
import { join } from './scope.ts';
import { opening, untimedFrame, type Timed } from './profiler.ts';
import type { Attachable, ColorFormat, DepthFormat, SizeSource, Spec, Surface } from './targets.ts';

export type VertexStruct = d.WgslStruct<{ position: d.Vec4f }>;

export type Screen = Pick<Surface, 'format' | 'view'> &
  SizeSource & { readonly output?: undefined };
export type ColorTarget = Attachable<ColorFormat>;
export type DepthTarget = Attachable<DepthFormat>;
export type ClearColor = readonly [number, number, number, number];

/** The pixel of a drawing typed by its vertex alone, which promises an output nothing of it. */
type Unsaid<X> = X extends unknown ? unknown : never;

/** Describes a target a pass writes beside colour, depth and motion. */
export interface Output<X = never, P = Unsaid<X>> {
  readonly target: ColorTarget;
  /**
   * Returns what a drawing leaves in the target: from the colour it draws at a pixel, its
   * interpolated vertex, and what its `pixelOf` returned. Ask for fields in the parameters' types,
   * and only drawings that have them go into the pass. Default none, for a target only your own
   * pipelines write.
   * @gpu
   */
  readonly write?: (color: d.v4f, vertex: X, pixel: P) => d.v4f | d.v4u | d.v4i;
  /** Resolves a multisampled `target` into this one. Default none. */
  readonly resolve?: ColorTarget;
  /** Blends drawings over each other in the target. Default none. */
  readonly blend?: GPUBlendState;
  /** Sets what the target holds where nothing draws. Default zeros. */
  readonly clearColor?: ClearColor;
}
export type Outputs<X = never, P = Unsaid<X>> = Readonly<Record<string, Output<X, P>>>;

export interface Plan<O extends Outputs = Outputs> {
  /** Sets the target or surface that drawings colour. Default none. */
  readonly color?: ColorTarget | Screen;
  /** Resolves a multisampled `color` into this target or surface. Default none. */
  readonly resolve?: ColorTarget | Screen;
  /** Sets the colour where nothing draws, as the pass opens. Default transparent black. */
  readonly clearColor?: ClearColor;
  /** Sets the target that drawings test and write their depth in. Default none. */
  readonly depth?: DepthTarget;
  /** Tests the `depth` another pass wrote, and keeps it as it is. Default false. */
  readonly depthReadOnly?: boolean;
  /**
   * Stores how far each pixel's surface moved, as its previous UV position less the current one,
   * in an `rg16float` target. `history.previously` gives the previous position, by running a
   * drawing's `at` with last frame's camera and `temporal` fills. Default none.
   */
  readonly motion?: ColorTarget;
  /** Sets further targets by name. Default none. */
  readonly outputs?: O & { readonly [K in 'color' | 'motion' | 'depth']?: never };
  /** Fills the camera, whose `reversed` says which way depth runs. Default none. */
  readonly camera?: View;
  /** Binds these targets, parts and modules once for every pipeline of the pass. Default none. */
  readonly shared?: readonly bindings.Shareable[];
  /**
   * Shifts positions for the rasteriser alone, such as `aa.jitter`. Default none.
   * @gpu
   */
  readonly jitter?: (position: d.v4f) => d.v4f;
  /**
   * Pushes depth away from the eye, as shadow maps need. Drawings take a pass with one, even of
   * zero, for a shadow map. Default none.
   */
  readonly bias?: { readonly constant?: number; readonly slope?: number };
  /**
   * Returns whether a layer draws in this frame, or the whole pass, layer 0, without layers.
   * `record` skips the others, and drawings skip work for them, such as culling. Default always.
   * @cpu
   */
  readonly active?: (layer: number) => boolean;
  /** Labels the pass in captures. Default none. */
  readonly label?: string;
}

/** What a drawing leaves at a pixel: its colour, or a struct with that `color` and more. */
export type Pixel = d.v4f | { readonly color: d.v4f };

/** Describes the pipeline of a drawing, whose stages the pass writes. */
export interface Shaders<V extends VertexStruct = VertexStruct, P extends Pixel = Pixel> {
  /** Labels the pipeline in captures. Default none. */
  readonly label?: string;
  /** Holds a vertex: its `position` in clip space, and what it carries to pixels. */
  readonly Vertex: V;
  /**
   * Places a vertex, exactly alike in every pipeline, so a later one can test for `equal` depth.
   * @gpu
   */
  readonly at: (vertexIndex: number, instanceIndex: number) => d.Infer<V>;
  /**
   * Returns the colour at a pixel, or a struct with that `color` and what `depthOf`, `sampleMask`
   * and the pass's `outputs` read. The vertex comes interpolated, its `position` the pixel's. A drawing into
   * depth alone goes without. Default none.
   * @gpu
   */
  readonly pixelOf?: (vertex: d.Infer<V>) => P;
  /**
   * Returns true where the shape is cut away. Into depth alone it runs without `pixelOf`, so a
   * shadow needs none of the fills that shading reads. Default none.
   * @gpu
   */
  readonly cutout?: (vertex: d.Infer<V>) => boolean;
  /**
   * Returns the depth of a pixel, such as an impostor's. Default the rasterised depth.
   * @gpu
   */
  readonly depthOf?: (pixel: P) => number;
  /**
   * Returns the samples a pixel covers, bit `i` for sample `i`. Default every sample.
   * @gpu
   */
  readonly sampleMask?: (vertex: d.Infer<V>, pixel: P) => number;
  /** Blends the colour. A blended drawing writes no depth, unless `depthStencil` says so. Default none. */
  readonly blend?: GPUBlendState;
  /** Overrides the pass's depth test and writes. Default the pass's. */
  readonly depthStencil?: Omit<GPUDepthStencilState, 'format'>;
  /** Default a triangle list without culling. */
  readonly primitive?: GPUPrimitiveState;
  /**
   * Writes `'color'` and leaves motion and `outputs` as where nothing drew, or untouched when
   * blended, for a sky or a tint; or writes `'depth'` alone, for a prepass. Default every target.
   */
  readonly only?: 'color' | 'depth';
  /** Covers as many samples as the colour's alpha says, in a pass with `color`. Default false. */
  readonly alphaToCoverage?: boolean;
  /**
   * Carries a field to pixels `'flat'`, from a primitive's first vertex, or `'linear'` along the
   * screen, as in `{ color: 'flat' }`. Default in perspective, and integers flat.
   */
  readonly interpolate?: {
    readonly [K in Exclude<keyof d.Infer<V>, 'position'>]?: 'flat' | 'linear';
  };
}

/** Describes a drawing with one pipeline, for `passes.drawing`. */
export interface DrawingOptions<
  V extends VertexStruct = VertexStruct,
  P extends Pixel = Pixel,
> extends Shaders<V, P> {
  /**
   * Holds the indices that `pass.drawIndexed` reads. Give them here, since `pass.setIndexBuffer`
   * would override those of every later drawing in the pass. Default none.
   */
  readonly indices?: TgpuBuffer<d.BaseData> & IndexFlag;
  /**
   * Records the draw. The pipeline and `indices` are set.
   * @cpu
   */
  draw(pass: TgpuRenderCommands): void;
}

/** What a drawing made for one pass. */
export interface Drawn {
  /**
   * Records kernels to run before the pass, such as a list of what it sees, for the layers that
   * the pass's `active` returns true for. Default none.
   */
  prepare?(pass: TgpuComputePass): void;
  /** Records the drawing. `layer` is the one the pass draws into, 0 without layers. */
  draw(pass: TgpuRenderCommands, layer: number): void;
  initAsync(compile?: pipelines.Compile): Promise<void>;
  /** Frees what the drawing allocated for the pass. */
  destroy?(): void;
}

/**
 * Builds what it draws with for a pass. `passes.drawing` makes one from its shaders. Write the
 * function yourself for several pipelines, or for buffers per pass such as a list of what it sees.
 * `X` is the vertex and `P` the pixel it hands the pass's `outputs`: `Drawing` goes into any pass,
 * and a parameter typed `Drawing<unknown>` takes any drawing.
 */
export type Drawing<X = never, P = Unsaid<X>> = (pass: Pass<Outputs<X, P>>) => Drawn;

/** A drawing whose shaders take fills of their own. */
export interface Fillable<X = never, P = Unsaid<X>> extends Drawing<X, P> {
  /**
   * Returns this drawing with more of what its shaders read, such as `tiles.pipe(water.inject())`.
   * Its fills come after its pass's, in the order piped, and the last one wins.
   */
  pipe(fill: Inject): this;
}

/** Describes the pipelines a pass takes, for `createRenderPipeline`. */
export interface PassState {
  /** Holds the state of each colour target by name: `color`, `motion` and those of `outputs`. */
  readonly targets?: Record<string, GPUColorTargetState>;
  readonly depthStencil?: GPUDepthStencilState;
  readonly multisample?: GPUMultisampleState;
}

/** Configures the pass that `begin` or `record` opens. */
export interface BeginOptions<O extends Outputs = Record<never, never>> extends Timed {
  /** Clears the targets, or draws over what they hold. Default true. */
  readonly clear?: boolean;
  /**
   * Names the targets nothing reads after this pass, such as `['depth']`, which it leaves unstored.
   * It still stores what they resolve into, and a `depthReadOnly` depth. Default none.
   */
  readonly discard?: readonly ('color' | 'motion' | 'depth' | (keyof O & string))[];
  /**
   * Draws one layer of targets with several, from 0. `begin` needs it there. Default every layer
   * for `record`.
   */
  readonly layer?: number;
}

/** Configures one `record`. */
export interface RecordOptions<O extends Outputs = Record<never, never>> extends BeginOptions<O> {
  /** Draws these in this order, such as a list chosen each frame. Default everything added. */
  readonly drawings?: readonly ((pass: Pass<O>) => Drawn)[];
}

export interface Pass<O extends Outputs = Record<never, never>> extends Injectable, Disposable {
  readonly outputs: O;
  /** Holds the state that a pipeline of your own needs to draw into the pass. */
  readonly state: PassState;
  /** Counts the layers `record` draws, a render pass each: the targets' `layers`. */
  readonly layers: number;
  readonly reversed: boolean;
  /** Reports whether the pass has a `bias`, as one into a shadow map does. */
  readonly biased: boolean;
  /** Reports the size drawn, in pixels. */
  readonly region: SizeSource;
  /**
   * Returns whether a layer draws in this frame, or the whole pass without layers. In a drawing's
   * `prepare`, returns whether to prepare the layer.
   */
  active(layer?: number): boolean;
  /** Fills the camera and what was piped in, for a pipeline or kernel of your own. */
  inject(): Inject;
  /**
   * Returns a pass over the same targets whose drawings also read these fills, such as
   * `light.inject()`. They come after the camera and `shared`, in the order piped, and the last
   * one wins. Both passes record the drawings added to either, each with the fills of the pass it
   * was added through. Pipe once and keep the pass, since a drawing is built again for each.
   */
  pipe(fill: Inject): Pass<O>;
  /** Builds a pipeline that writes the pass's targets. Drawings with several call it for each. */
  pipeline<V extends VertexStruct, P extends Pixel>(shaders: Shaders<V, P>): TgpuRenderPipeline;
  /**
   * Builds drawings for this pass, which `record` draws in the order added. One that `draw` or a
   * `record` with `drawings` meets first is built there and kept, which holds the frame until it
   * compiles, so hold your drawings rather than make them in a frame.
   */
  add(...drawings: ((pass: Pass<O>) => Drawn)[]): void;
  /** Frees what a drawing made for these targets, and leaves it out of `record`. */
  remove(drawing: (pass: Pass<O>) => Drawn): void;
  /** Compiles the pipelines of every drawing added. */
  initAsync(compile?: pipelines.Compile): Promise<void>;
  /**
   * Clears the targets and draws everything added, in order, each layer in a render pass, after one
   * compute pass for the drawings with a `prepare`. Records nothing where `active` returns false.
   */
  record(frame: Frame | TgpuCommandEncoder, options?: RecordOptions<O>): void;
  /**
   * Records what a drawing needs computed before `draw`, such as the cull of its instances, for one
   * `layer` or every active one. `record` does it for you: call it before a `begin` of your own.
   */
  prepare(pass: TgpuComputePass, drawing: (pass: Pass<O>) => Drawn, layer?: number): void;
  /** Opens a render pass on the targets, for `draw` and pipelines of your own. */
  begin(frame: Frame | TgpuCommandEncoder, options?: BeginOptions<O>): TgpuRenderPass;
  /**
   * Draws into a render pass on targets like these, from `begin` or your own, or a bundle. Give it
   * the `layer` that pass draws, where the targets have several. A bundle keeps the buffers and bind
   * groups of the moment you record it, so record it again once the drawing replaces one.
   */
  draw(pass: TgpuRenderCommands, drawing: (pass: Pass<O>) => Drawn, layer?: number): void;
  /** Frees what every drawing made for these targets. Leaves the targets. */
  destroy(): void;
}

const fillable = <X, P>(draw: Drawing<X, P>, fills: Inject = (cfg) => cfg): Fillable<X, P> =>
  Object.assign((pass: Pass<Outputs<X, P>>) => draw(pass.pipe(fills)), {
    pipe: (fill: Inject) => fillable(draw, (cfg) => fill(fills(cfg))),
  }) as Fillable<X, P>;

/**
 * Describes a drawing with one pipeline.
 *
 * @returns a drawing to `add` to passes
 */
export function drawing<
  V extends VertexStruct,
  P extends Pixel,
  const W extends 'color' | 'depth' | undefined = undefined,
>(
  options: DrawingOptions<V, P> & { readonly only?: W },
): Fillable<W extends string ? never : d.Infer<V>, W extends string ? never : P> {
  return fillable((pass) => {
    const { indices } = options;
    const pipeline = pass.pipeline(options);
    const made = indices ? pipeline.withIndexBuffer(indices) : pipeline;
    return {
      draw(into) {
        into.setPipeline(made);
        options.draw(into);
      },
      initAsync: (compile = pipelines.compile) => compile([made]),
    };
  });
}

/** Describes a vertex of the full-screen triangle, with UV from the top left. */
export const ScreenVertex = /* @__PURE__ */ d.struct({ position: d.vec4f, uv: d.vec2f });

/**
 * Covers the screen with one triangle at depth 0, as in
 * `passes.drawing({ ...passes.fullScreen, pixelOf })`.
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
  draw: (pass: TgpuRenderCommands) => pass.draw(3),
};

/**
 * Holds the layer drawn, from 0, in the pipelines of a pass into layers, and 0 in others.
 * `cameras.layered` picks the layer's view by it.
 */
export const layer = /* @__PURE__ */ tgpu.accessor(d.u32, 0);

export const Region = /* @__PURE__ */ d.struct({
  /** Holds the width and height drawn, in pixels. */
  size: d.vec2f,
  /** Holds the pixels per point. */
  pixelRatio: d.f32,
});

/** Holds the region a pass draws, for shaders that size things in pixels or points. */
export const viewport = /* @__PURE__ */ tgpu.accessor(
  Region,
  /* @__PURE__ */ unfilled(
    'the `passes.viewport`',
    'scene',
    'the `passes.create` pass it draws in',
  ),
);

/** Holds the samples per pixel of the pass a pipeline draws into. */
export const sampleCount = /* @__PURE__ */ tgpu.slot(1);

/** Holds whether the pass a pipeline draws into writes depth alone, as a prepass does. */
export const depthOnly = /* @__PURE__ */ tgpu.slot(false);

/** Holds whether the pass a pipeline draws into has a `bias`, as one into a shadow map does. */
export const biased = /* @__PURE__ */ tgpu.slot(false);

const Layering = /* @__PURE__ */ tgpu
  .bindGroupLayout({ layer: { uniform: d.u32 } })
  .$name('layering');
const layered = /* @__PURE__ */ tgpu
  .fn(
    [],
    d.u32,
  )(() => Layering.$.layer)
  .$name('layered');

type Attachment = ColorTarget | DepthTarget | Screen;
const isScreen = (target: Attachment): target is Screen => !('output' in target);
const specOf = (target: Attachment): Partial<Spec> => (isScreen(target) ? {} : target.spec);
const regionOf = (target: Attachment) => (isScreen(target) ? target : target.region);
const viewOf = (target: Attachment, frame: Frame | TgpuCommandEncoder, at: number) =>
  isScreen(target) ? target.view(frame as Frame) : target.layers[at];
const isTransient = (target: Attachment) => !isScreen(target) && target.transient;

/** What motion holds where nothing drew: beyond any on-screen motion, and exact in `rg16float`. */
const UNMOVED = 16384;

/** Tells whether a drawing wrote this motion, so where none did you can work it out from depth. */
export const moved = (motion: d.v2f) => {
  'use gpu';
  return motion.x <= UNMOVED / 2;
};

/** The colour attachments in location order: the main colour, motion, then the outputs. */
function channelsOf(plan: Plan) {
  const { color, motion, outputs = {} } = plan;
  return [
    ...(color ? [{ ...plan, key: 'color', target: color }] : []),
    ...(motion
      ? [{ key: 'motion', target: motion, clearColor: [UNMOVED, UNMOVED, 0, 0] as const }]
      : []),
    ...Object.entries(outputs).map(([key, output]) => ({ ...output, key })),
  ].map(
    (
      each: Omit<Output, 'target' | 'resolve'> &
        Pick<Plan, 'resolve'> & {
          readonly key: string;
          readonly target: ColorTarget | Screen;
        },
    ) => {
      const { key, target, resolve, write, blend, clearColor: clear = [0, 0, 0, 0] } = each;
      return { key, target, resolve, write, blend, format: target.format, clear };
    },
  );
}

/** Keeps the drawn region in a uniform, made once a shader reads it and written when it changes. */
function viewportOf(root: TgpuRoot, region: SizeSource) {
  let made: (TgpuBuffer<typeof Region> & UniformFlag) | undefined;
  const written = new Float32Array(4);
  const place = () => {
    if (!made) return;
    const { width, height, pixelRatio = 1 } = region;
    if (written[0] === width && written[1] === height && written[2] === pixelRatio) return;
    written[0] = width;
    written[1] = height;
    written[2] = pixelRatio;
    made.write(written.buffer);
  };
  const reading = () => {
    made ??= root.createBuffer(Region).$usage('uniform').$name('viewport');
    place();
    return made.as('uniform');
  };
  return { place, reading };
}

const BEGIN: RecordOptions = /* @__PURE__ */ Object.freeze({});
/** More drawings than a program has, for finding one that makes them in each frame. */
const MANY = 200;

/**
 * Describes a render pass by its targets. Pipe in what its shaders read, as in
 * `passes.create(root, plan).pipe(light.inject())`.
 *
 * @param plan the targets, the camera and how to draw
 * @returns a pass you add drawings to, record each frame and destroy
 */
export function create<const O extends Outputs = Record<never, never>>(
  root: TgpuRoot,
  plan: Plan<O>,
): Pass<O> {
  const { camera, active = () => true, label } = plan;
  const channels = channelsOf(plan as Plan);
  const { depth: deep, depthReadOnly = false } = plan;
  const attached = [...channels, ...(deep ? [{ key: 'depth', target: deep }] : [])];
  const [lead] = attached;
  if (!lead) throw new Error('passes: give the pass a target.');
  const { target: main } = lead;
  const { samples = 1, layers = 1 } = specOf(main);
  // WebGPU would skip the layers that only one target has, and reports samples late, without a name
  for (const { key, target } of attached) {
    const { samples: each = 1, layers: count = 1 } = specOf(target);
    if (each === samples && count === layers) continue;
    throw new Error(
      `passes: \`${key}\` has samples ${each} and layers ${count}, and \`${lead.key}\` samples ${samples} and layers ${layers}. A pass needs the same for all its targets.`,
    );
  }
  if ((camera?.layers ?? layers) !== layers) {
    throw new Error(
      `passes: the camera has ${camera?.layers} views, and the targets have ${layers} layers. A layered camera needs a view for each.`,
    );
  }
  const fades = attached.some(({ target }) => isTransient(target));
  const region = regionOf(main);
  const backwards = camera?.reversed ?? false;

  const state: PassState = {
    ...(channels.length && {
      targets: Object.fromEntries(
        channels.map(({ key, format, blend }) => [key, { format, ...(blend && { blend }) }]),
      ),
    }),
    ...(deep && {
      depthStencil: {
        format: deep.format,
        depthCompare: backwards ? 'greater' : 'less',
        depthWriteEnabled: !depthReadOnly,
        ...(plan.bias && {
          depthBias: plan.bias.constant ?? 0,
          depthBiasSlopeScale: plan.bias.slope ?? 0,
        }),
      },
    }),
    ...(samples > 1 && { multisample: { count: samples } }),
  };

  const viewed = viewportOf(root, region);
  const shared = plan.shared?.length ? bindings.share(root, plan.shared) : undefined;
  const groups =
    layers > 1
      ? Array.from({ length: layers }, (_, at) =>
          root.createBindGroup(Layering, { layer: root.createBuffer(d.u32, at).$usage('uniform') }),
        )
      : undefined;
  const given: Inject = (cfg) => {
    const seen = camera ? cfg.pipe(camera.inject()) : cfg;
    return (shared ? seen.pipe(shared.inject()) : seen)
      .with(viewport, viewed.reading)
      .with(sampleCount, samples)
      .with(depthOnly, !channels.length)
      .with(biased, !!plan.bias)
      .with(layer, groups ? layered : 0)
      .with(reversed, backwards);
  };

  const chosen = (at: number | undefined) => {
    if (at === undefined && groups) {
      throw new Error(
        `passes: the targets have ${layers} layers. Say which to draw, as in \`begin(frame, { layer })\` and \`draw(pass, drawing, layer)\`. \`record\` draws them all.`,
      );
    }
    return at ?? 0;
  };

  const bind = (pass: TgpuRenderCommands, at: number) => {
    viewed.place();
    if (shared) shared.bind(pass);
    if (groups) pass.setBindGroup(Layering, groups[at]);
  };

  const open = (
    target: Frame | TgpuCommandEncoder,
    clear: boolean,
    at: number,
    timestampWrites: GPURenderPassTimestampWrites | undefined,
    discard: readonly string[] | undefined,
  ) => {
    // Where a device has no transient attachments, WebGPU reports nothing and the pass reads zeros
    if (fades && (!clear || (depthReadOnly && deep?.transient))) {
      throw new Error(
        'passes: a transient target keeps nothing to load. Give it `transient: false`.',
      );
    }
    const loadOp = clear ? 'clear' : 'load';
    const storeOf = (key: string, to: Attachment) =>
      isTransient(to) || discard?.includes(key) ? 'discard' : 'store';
    const colorAttachments = channels.map(
      (channel) =>
        ({
          view: viewOf(channel.target, target, at),
          ...(channel.resolve && { resolveTarget: viewOf(channel.resolve, target, at) }),
          loadOp,
          storeOp: storeOf(channel.key, channel.target),
          clearValue: channel.clear,
        }) as const,
    );
    const stencil = deep?.format.includes('stencil');
    const pass = encoderOf(target).beginRenderPass({
      ...(label && { label: groups ? `${label} ${at}` : label }),
      colorAttachments,
      ...(deep && {
        depthStencilAttachment: depthReadOnly
          ? {
              view: deep.layers[at],
              depthReadOnly: true,
              ...(stencil && { stencilReadOnly: true }),
            }
          : {
              view: deep.layers[at],
              depthLoadOp: loadOp,
              depthStoreOp: storeOf('depth', deep),
              depthClearValue: backwards ? 0 : 1,
              ...(stencil && { stencilLoadOp: loadOp, stencilStoreOp: storeOf('depth', deep) }),
            },
      }),
      ...(timestampWrites && { timestampWrites }),
    });
    const { width, height } = region;
    if (!isScreen(main)) {
      const [full = 0, tall = 0] = main.output.props.size as readonly number[];
      if (width < full || height < tall) {
        pass.setViewport(0, 0, width, height, 0, 1);
        pass.setScissorRect(0, 0, width, height);
      }
    }
    bind(pass, at);
    return pass;
  };

  // Passes piped from one another record together, so what they built is keyed by its fills too
  const drawn = new Map<Drawing, Map<Inject, Drawn>>();
  const added = new Set<Drawn>();
  const all = () => [...drawn.values()].flatMap((each) => [...each.values()]);
  const free = (item: Drawing) => {
    const made = [...(drawn.get(item)?.values() ?? [])];
    drawn.delete(item);
    for (const each of made) added.delete(each);
    freeEach(made.map((each) => () => each.destroy?.()));
  };
  const initAsync = async (compile: pipelines.Compile = pipelines.compile) => {
    const done = new Set<Drawn>();
    // Drawings added while others compile compile too
    for (let next = all(); next.length;) {
      for (const each of next) done.add(each);
      await compile(next);
      next = all().filter((each) => !done.has(each));
    }
  };
  const destroy = () => {
    leave();
    freeEach([...drawn.keys()].map((item) => () => free(item)));
  };
  const leave = join(root, { initAsync, destroy });

  /** The one layer that `prepare` is for, or every layer. */
  let alone: number | undefined;
  const prepare = (kernels: TgpuComputePass, each: Drawn, at: number | undefined) => {
    alone = at;
    shared?.bind(kernels);
    try {
      each.prepare?.(kernels);
    } finally {
      alone = undefined;
    }
  };

  let late = 0;
  const passOf = (inject: Inject): Pass<O> => {
    const drawnBy = (item: Drawing) => {
      let filled = drawn.get(item);
      if (!filled) drawn.set(item, (filled = new Map()));
      let made = filled.get(inject);
      if (!made) filled.set(inject, (made = item(pass as unknown as Pass)));
      return made;
    };
    /** Finds what a drawing made, for a frame, which should build few. */
    const met = (item: Drawing) => {
      const made = drawn.get(item)?.get(inject);
      if (made) return made;
      if (++late === MANY) {
        console.warn(
          `passes: ${MANY} drawings were built as they were drawn, each with its own pipelines. Make drawings, and passes with \`pipe\`, once instead of in each frame.`,
        );
      }
      return drawnBy(item);
    };

    const pass: Pass<O> = {
      outputs: (plan.outputs ?? {}) as O,
      state,
      layers,
      reversed: backwards,
      biased: !!plan.bias,
      region,
      active: (at = 0) => (alone === undefined || at === alone) && active(at),
      inject: () => inject,
      pipe: (fill) => passOf((cfg) => fill(inject(cfg))),

      pipeline(shaders) {
        const made = root
          .pipe(inject)
          .createRenderPipeline(stagesOf(plan as Plan, state, channels as Channel[], shaders));
        return shaders.label === undefined ? made : made.$name(shaders.label);
      },

      add(...drawings) {
        for (const item of drawings as Drawing[]) added.add(drawnBy(item));
      },
      remove: (item) => free(item as Drawing),

      initAsync,

      record(target, { drawings, clear = true, discard, layer: one, timestampWrites } = BEGIN) {
        const draws = (at: number) => (one === undefined || at === one) && active(at);
        // One pass per active layer, timed from the start of the first to the end of the last
        let first = -1;
        let last = -1;
        for (let at = 0; at < layers; at++) {
          if (!draws(at)) continue;
          if (first < 0) first = at;
          last = at;
        }
        if (last < 0) {
          if (timestampWrites) untimedFrame(target, timestampWrites);
          return;
        }
        const items = drawings ? (drawings as Drawing[]).map(met) : added;
        let kernels: TgpuComputePass | undefined;
        for (const each of items) {
          if (!each.prepare) continue;
          const timed = timestampWrites && opening(timestampWrites, true, false);
          kernels ??= encoderOf(target).beginComputePass({
            label: 'prepare',
            ...(timed && { timestampWrites: timed }),
          });
          prepare(kernels, each, one);
        }
        kernels?.end();
        for (let at = first; at <= last; at++) {
          if (!draws(at)) continue;
          const opens = at === first && !kernels;
          const timed = timestampWrites && opening(timestampWrites, opens, at === last);
          const begun = open(target, clear, at, timed, discard);
          for (const each of items) each.draw(begun, at);
          begun.end();
        }
      },

      prepare: (kernels, item, at) => prepare(kernels, met(item as Drawing), at),

      begin: (target, { clear = true, discard, layer: at, timestampWrites } = BEGIN) =>
        open(target, clear, chosen(at), timestampWrites, discard),
      draw(into, item, at) {
        const one = chosen(at);
        bind(into, one);
        met(item as Drawing).draw(into, one);
      },

      destroy,
      [Symbol.dispose]: destroy,
    };
    return pass;
  };
  return passOf(given);
}
