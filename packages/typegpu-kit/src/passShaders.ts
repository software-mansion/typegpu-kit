import { d, std, tgpu, type TgpuFragmentFn, type TgpuVertexFn } from 'typegpu';
import type { Ordered } from './workgroup.ts';
import { epoch } from './history.ts';
import * as pipelines from './pipelines.ts';
import type { Layout } from './passPlan.ts';
import type { Output, Shaders } from './passes.ts';

export const jitter = /* @__PURE__ */ tgpu.slot<Position>((p) => {
  'use gpu';
  return d.vec4f(p);
});

type Schema = d.AnyWgslData;
type Struct = d.WgslStruct;
type Held = Ordered;
export interface Written extends Output<never, never> {
  readonly schema: Held;
  /** Sets the value where no drawing covers the target. */
  readonly clear: GPUColor;
  readonly blend: GPUBlendState | undefined;
  /** Writes `clear` when a renderer leaves this output out, as if nothing drew there. */
  readonly unwritten: () => unknown;
  readonly varyings: Struct | undefined;
  /** Reports whether `vary` receives the previous frame's vertex. */
  readonly previous: boolean;
  readonly vary: ((current: never, previous: never) => unknown) | undefined;
  readonly write: (pixel: never, carried: never) => unknown;
}

export const recordOf = (out: Output<never, never>) => out as Written;
type VertexStruct = d.WgslStruct<{ position: d.Vec4f }>;
type Fragment = TgpuFragmentFn<Record<string, d.BaseData>, Record<string, d.AnyWgslData>>;

/** The stages and state of one pipeline, as `createRenderPipeline` takes them. */
interface Stages {
  readonly vertex: TgpuVertexFn;
  readonly fragment: Fragment;
  /**
   * Lists pipeline targets with the `color` target first, then the remaining targets in
   * description order.
   */
  readonly targets: Record<string, GPUColorTargetState>;
  /** The drawing's `depthStencil` state, or undefined if the description has no depth target. */
  readonly depthStencil: GPUDepthStencilState | undefined;
  readonly multisample: GPUMultisampleState;
  readonly primitive: GPUPrimitiveState | undefined;
}

type Depthless = Omit<Stages, 'fragment' | 'targets'> & {
  readonly fragment?: undefined;
  readonly targets?: undefined;
};
const INTEGERS = /* @__PURE__ */ new Set([
  'u32',
  'i32',
  'vec2u',
  'vec3u',
  'vec4u',
  'vec2i',
  'vec3i',
  'vec4i',
]);
type Interpolation = 'flat' | 'linear' | undefined;
type Interpolations = (key: string) => Interpolation;

/** Integer values require flat interpolation between shader stages. A schema's own stays. */
const io = (schema: Schema, how: Interpolation = undefined) => {
  const decorated = d.isDecorated(schema);
  if (decorated && schema.attribs.some(d.isInterpolateAttrib)) return schema;
  return how === 'flat' || INTEGERS.has(decorated ? schema.inner.type : schema.type)
    ? d.interpolate('flat', schema as d.U32)
    : how === 'linear'
      ? d.interpolate('linear', schema as d.F32)
      : schema;
};

const fieldsOf = (schema: Struct) => schema.propTypes as Record<string, Schema>;

// `add` checks each output against the drawing through `Fits`. The stages use `as never` because
// the stored outputs have different pixel and varying types
type Outputs = Readonly<Record<string, Written>>;

const DEPTH = 'fragDepth';
const MASK = 'sampleMask';

/** What a drawing's stages pass between them, built once for all its shaders. */
type Plan = ReturnType<typeof planOf>;

function planOf(Vertex: Struct, outputs: Outputs, how: Interpolations, fragmented: boolean) {
  const vertex = fieldsOf(Vertex);
  for (const field of [DEPTH, MASK]) {
    if (Object.hasOwn(vertex, field)) {
      throw new Error(`passes reserves vertex field '${field}'. Rename the renderer's field.`);
    }
  }
  const own = fragmented ? Object.keys(vertex).filter((key) => key !== 'position') : [];
  const between = Object.fromEntries(own.map((key) => [key, io(vertex[key], how(key))]));
  const carried = Object.entries(outputs).map(([key, out]) => {
    const varyings = out.varyings ? fieldsOf(out.varyings) : {};
    // A varying goes by its output and position, numbered on past a vertex field of that name
    const fields = Object.keys(varyings).map((name, at) => {
      let field = `${key}_${at}`;
      for (let n = 1; Object.hasOwn(vertex, field) || Object.hasOwn(between, field); n++) {
        field = `${key}_${at}_${n}`;
      }
      between[field] = io(varyings[name]);
      return { name, field };
    });
    return { key, out, fields };
  });
  return { own, carried, between };
}

type Position = (position: d.v4f) => d.v4f;

// Pipeline construction determines field names at runtime, so entry functions read and write
// fields by key
type Shell<F, In> = (options: {
  readonly in: Record<string, unknown>;
  readonly out: Record<string, unknown> | d.Void;
}) => (body: (input: In, Out: () => Record<string, unknown>) => unknown) => F;
const vertexShell = tgpu.vertexFn as unknown as Shell<
  TgpuVertexFn,
  { readonly vertexIndex: number; readonly instanceIndex: number }
>;
const fragmentShell = tgpu.fragmentFn as unknown as Shell<
  Fragment,
  Readonly<Record<string, unknown> & { position: d.v4f }>
>;

function vertexOf<V extends VertexStruct>(
  Vertex: V,
  at: (vertexIndex: number, instanceIndex: number) => d.Infer<V>,
  { own, carried, between }: Plan,

  invariant: boolean,
): TgpuVertexFn {
  const varied = carried.filter(({ out }) => out.vary);
  const current = tgpu.fn(at);
  const previous = current.with(epoch, 'previous');
  const before = varied.some(({ out }) => out.previous);

  return vertexShell({
    in: { vertexIndex: d.builtin.vertexIndex, instanceIndex: d.builtin.instanceIndex },
    out: {
      position: invariant ? d.invariant(d.builtin.position) : d.builtin.position,
      ...between,
    },
  })((input, Out) => {
    'use gpu';
    const here = current(input.vertexIndex, input.instanceIndex);
    let past = Vertex();
    if (before) past = previous(input.vertexIndex, input.instanceIndex);

    const out = Out();
    // Only the rasteriser sees jitter. Outputs need the original vertex position
    out.position = jitter.$(here.position);
    for (const key of tgpu.unroll(own)) out[key] = std.copy((here as Record<string, never>)[key]);
    for (const entry of tgpu.unroll(varied)) {
      const value = entry.out.vary!(here as never, past as never) as Record<string, unknown>;
      for (const each of tgpu.unroll(entry.fields)) {
        out[each.field] = std.copy(value[each.name]);
      }
    }
    return out;
  }).$name('vertex');
}

/** Fragment-written depth needs the same bias that the rasteriser applies to rasterised depth. */
interface Bias {
  readonly constant: number;
  readonly slope: number;
}

function fragmentOf<V extends VertexStruct, P>(
  Vertex: V,
  pixelOf: (vertex: d.Infer<V>) => P,
  plan: Plan,
  depthOf: ((pixel: P) => number) | undefined,
  bias: Bias,
  cutout: ((vertex: d.Infer<V>) => boolean) | undefined,
  sampleMask: ((vertex: d.Infer<V>, pixel: P) => number) | undefined,
): Fragment {
  const biased = bias.constant !== 0 || bias.slope !== 0;
  const all = plan.carried;

  return fragmentShell({
    in: { position: d.builtin.position, ...plan.between },
    out: {
      ...Object.fromEntries(plan.carried.map(({ key, out }) => [key, out.schema])),
      ...(depthOf && { [DEPTH]: d.builtin.fragDepth }),
      ...(sampleMask && { [MASK]: d.builtin.sampleMask }),
    },
  })((input, Out) => {
    'use gpu';
    const vertex = Vertex();
    vertex.position = std.copy(input.position);
    for (const key of tgpu.unroll(plan.own)) {
      (vertex as Record<string, unknown>)[key] = std.copy(input[key]);
    }
    if (cutout !== undefined) {
      if (cutout(vertex as d.Infer<V>)) std.discard();
    }
    const pixel = pixelOf(vertex as d.Infer<V>);

    const out = Out();
    for (const entry of tgpu.unroll(all)) {
      // Use an unread placeholder for outputs without varyings
      let carried = entry.out.varyings ? entry.out.varyings() : d.u32(0);
      for (const each of tgpu.unroll(entry.fields)) {
        (carried as Record<string, unknown>)[each.name] = std.copy(input[each.field]);
      }
      out[entry.key] = entry.out.write(pixel as never, carried as never);
    }

    if (depthOf !== undefined) {
      // Fragment-written depth bypasses pipeline bias, so add the same bias here
      const deep = depthOf(pixel);
      let biasedDepth = deep;
      if (biased) {
        const slope = std.max(std.abs(std.dpdx(deep)), std.abs(std.dpdy(deep)));
        biasedDepth = std.clamp(deep + slope * bias.slope + bias.constant, 0, 1);
      }
      out[DEPTH] = biasedDepth;
    }
    if (sampleMask !== undefined) out[MASK] = sampleMask(vertex as d.Infer<V>, pixel);
    return out;
  }).$name('fragment');
}

/** A depth-only fragment stage that only discards what `cutout` cuts out of the shape. */
function cutoutOf<V extends VertexStruct>(
  Vertex: V,
  plan: Plan,
  cutout: (vertex: d.Infer<V>) => boolean,
): Fragment {
  return fragmentShell({
    in: { position: d.builtin.position, ...plan.between },
    out: d.Void,
  })((input) => {
    'use gpu';
    const vertex = Vertex();
    vertex.position = std.copy(input.position);
    for (const key of tgpu.unroll(plan.own)) {
      (vertex as Record<string, unknown>)[key] = std.copy(input[key]);
    }
    if (cutout(vertex as d.Infer<V>)) std.discard();
  }).$name('cutout');
}

const cleared = (out: Written): Written => ({
  ...out,
  varyings: undefined,
  previous: false,
  vary: undefined,
  write: out.unwritten,
});

const biasOf = (format: GPUTextureFormat, constant: number, slope: number): Bias => {
  const step =
    format === 'depth16unorm' ? 2 ** -16 : format.startsWith('depth24') ? 2 ** -24 : 2 ** -23;
  return { constant: constant * step, slope };
};

const writesStencil = (state: Omit<GPUDepthStencilState, 'format'>) =>
  (state.stencilWriteMask ?? 0xffffffff) !== 0 &&
  [state.stencilFront, state.stencilBack].some(
    (face) =>
      face && [face.passOp, face.failOp, face.depthFailOp].some((op) => op && op !== 'keep'),
  );

export function stagesFor(
  layout: Layout,
  left: ReadonlySet<string>,
  replaced: ReadonlyMap<string, Written>,
) {
  const { attachments, samples } = layout;
  const depthAlone = attachments.length === 0;
  const blends = new Map(
    attachments.map(({ key, write, blend }) => [key, blend ?? (replaced.get(key) ?? write)?.blend]),
  );

  const bias = layout.depth
    ? biasOf(layout.depth.format, layout.bias.constant, layout.bias.slope)
    : { constant: 0, slope: 0 };
  const stagesOf = <V extends VertexStruct, P>(shaders: Shaders<V, P>): Stages | Depthless => {
    const { Vertex, at, pixelOf, color: own, blend, writeMask, depthStencil: state } = shaders;
    const { invariant = false, flat = [], linear = [], primitive, cutout } = shaders;
    const { alphaToCoverage = false, sampleMask } = shaders;
    // Without a depth target there is no depth to write
    const depthOf = layout.depth ? shaders.depthOf : undefined;
    const flatKeys: readonly string[] = flat;
    const linearKeys: readonly string[] = linear;
    const how = (key: string): Interpolation =>
      flatKeys.includes(key) ? 'flat' : linearKeys.includes(key) ? 'linear' : undefined;
    const { translucent = false } = shaders;
    if (translucent && depthAlone) {
      throw new Error(
        'A translucent drawing leaves depth unchanged. Add it to a pass with a colour target.',
      );
    }
    if (translucent && blend) {
      throw new Error('passes: a translucent drawing blends on its own; leave out `blend`.');
    }
    if (layout.depth?.readOnly && state && (state.depthWriteEnabled || writesStencil(state))) {
      throw new Error(
        `passes: a drawing can't write '${layout.depth.name}', which is marked \`depthTest\`. Leave depth and stencil writes out of its \`depthStencil\`.`,
      );
    }

    const blending = blend ?? (translucent ? pipelines.blend.over : undefined);
    // Omitted outputs write their clear for opaque drawings and preserve contents for blended
    // drawings
    const masked = (key: string) =>
      writeMask === 0 ||
      (left.has(key) && (blending !== undefined || blends.get(key) !== undefined));
    const fragmented =
      !depthAlone || depthOf !== undefined || cutout !== undefined || sampleMask !== undefined;
    // Into depth alone, a cutout runs without `pixelOf` unless the depth or mask needs it
    const cutAlone =
      depthAlone && depthOf === undefined && sampleMask === undefined && cutout !== undefined;

    if (!depthAlone && !pixelOf) {
      throw new Error('passes requires `pixelOf` for a drawing into colour or output targets.');
    }
    if (layout.color && !own) {
      throw new Error('passes requires a `color` writer for the primary attachment.');
    }
    if (shaders.depthOf && !pixelOf)
      throw new Error('passes requires `pixelOf` for a drawing with `depthOf`.');
    if (sampleMask && !pixelOf)
      throw new Error('passes requires `pixelOf` for a drawing with `sampleMask`.');
    if (sampleMask && alphaToCoverage) {
      throw new Error('passes: a drawing takes `sampleMask` or `alphaToCoverage`, not both.');
    }

    const drawn = Object.fromEntries(
      attachments.map(({ key, primary, write, schema }) => {
        if (primary) return [key, recordOf(own!)];
        const writer = replaced.get(key) ?? write;
        if (!writer) {
          // An omitted native-only attachment still occupies its location, with writes masked.
          return [
            key,
            {
              schema,
              write: () => {
                'use gpu';
                return schema();
              },
            },
          ];
        }
        if (masked(key) || left.has(key)) return [key, cleared(writer)];
        return [key, writer];
      }),
    );
    const plan = planOf(Vertex, drawn, how, fragmented);

    const vertex = {
      vertex: vertexOf(Vertex, at, plan, invariant),
      depthStencil: layout.state.depthStencil && {
        ...layout.state.depthStencil,
        ...(translucent && { depthWriteEnabled: false }),
        ...state,
      },
      multisample: {
        count: samples,
        ...(alphaToCoverage && samples > 1 && { alphaToCoverageEnabled: true }),
      },
      primitive,
    } satisfies Depthless;
    if (!fragmented) return vertex;

    return {
      ...vertex,
      fragment: cutAlone
        ? cutoutOf(Vertex, plan, cutout)
        : fragmentOf(Vertex, pixelOf!, plan, depthOf, bias, cutout, sampleMask),
      targets: Object.fromEntries(
        attachments.map(({ key, primary, format }) => {
          const mixed = primary ? blending : blends.get(key);
          return [
            key,
            {
              format,
              ...(mixed && { blend: mixed }),
              ...(primary && writeMask !== undefined ? { writeMask } : {}),
              ...(masked(key) || (left.has(key) && !layout.writers[key]) ? { writeMask: 0 } : {}),
            },
          ];
        }),
      ),
    };
  };
  return stagesOf;
}
