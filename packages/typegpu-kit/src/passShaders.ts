import { d, std, tgpu, type TgpuFragmentFn, type TgpuVertexFn } from 'typegpu';
import * as history from './history.ts';
import type { PassState, Pixel, Plan, Shaders, VertexStruct } from './passes.ts';

/** One colour attachment, as a drawing's stages write it. */
export interface Channel {
  readonly key: string;
  readonly format: GPUTextureFormat;
  readonly blend?: GPUBlendState | undefined;
  /** What the target holds where nothing drew. */
  readonly clear: GPUColorDict;
  /** Absent for `color` and `motion`, and for outputs only native pipelines write. */
  readonly write?: ((color: never, vertex: never) => unknown) | undefined;
}

/** The colour of a pixel, which is that colour or a struct that holds it. */
const colorOf = (pixel: unknown) => {
  'use gpu';
  if (std.typeOf(pixel) === d.vec4f) return std.copy(pixel as d.v4f);
  return std.copy((pixel as { readonly color: d.v4f }).color);
};

/** UV y increases downwards. The constant half-offset cancels when subtracting positions. */
const uvOf = (clip: d.v4f) => {
  'use gpu';
  return (clip.xy / clip.w) * d.vec2f(0.5, -0.5);
};

/** Raises a depth the fragment writes as the rasteriser's bias would raise its own. */
const raised = (deep: number, constant: number, slope: number) => {
  'use gpu';
  const steep = std.max(std.abs(std.dpdx(deep)), std.abs(std.dpdy(deep)));
  return std.clamp(deep + steep * slope + constant, 0, 1);
};

/** The depth one unit of constant bias adds. */
const biasStep = (format: GPUTextureFormat) =>
  format === 'depth16unorm' ? 2 ** -16 : format.startsWith('depth24') ? 2 ** -24 : 2 ** -23;

const schemaOf = (format: GPUTextureFormat) =>
  format.endsWith('uint') ? d.vec4u : format.endsWith('sint') ? d.vec4i : d.vec4f;

// The fields come from the drawing's vertex at runtime, so the entry functions go by key
type Values = Record<string, unknown>;
type Shell<F, In> = (io: {
  readonly in: Values;
  readonly out: Values | d.Void;
}) => (body: (input: In, Out: () => Values) => unknown) => F;
const vertexShell = tgpu.vertexFn as unknown as Shell<
  TgpuVertexFn,
  { readonly vertexIndex: number; readonly instanceIndex: number }
>;
const fragmentShell = tgpu.fragmentFn as unknown as Shell<
  TgpuFragmentFn<Record<string, d.BaseData>, Record<string, d.AnyWgslData>>,
  Values & { readonly position: d.v4f; readonly clip_now: d.v4f; readonly clip_before: d.v4f }
>;

/** Builds the stages and state that `createRenderPipeline` takes to draw `shaders` into a pass. */
export function stagesOf<V extends VertexStruct, P extends Pixel>(
  { jitter, bias = {} }: Pick<Plan, 'jitter' | 'bias'>,
  { depthStencil: deep, multisample }: PassState,
  channels: readonly Channel[],
  shaders: Shaders<V, P>,
) {
  const { Vertex, at, cutout, sampleMask, blend, writeMask, primitive } = shaders;
  const { invariant = false, colorOnly = false, alphaToCoverage = false } = shaders;
  const flat: readonly string[] = shaders.flat ?? [];
  const linear: readonly string[] = shaders.linear ?? [];
  const depthOf = deep && shaders.depthOf;
  const pixelOf = shaders.pixelOf!;
  // Into depth alone, a drawing needs no fragments, and a cutout none of what its shading reads
  const shaded = channels.length > 0 || !!depthOf || !!sampleMask;
  if (shaded && !shaders.pixelOf) {
    throw new Error(
      'passes: a drawing needs `pixelOf` to write colour, `depthOf` or `sampleMask`.',
    );
  }

  const colored = channels.some(({ key }) => key === 'color');
  const moving = !colorOnly && channels.some(({ key }) => key === 'motion');
  const extras = channels
    .filter(({ key }) => key !== 'color' && !(moving && key === 'motion'))
    .map(({ key, format, clear, write }) => {
      const { r, g, b, a } = clear;
      const cleared = schemaOf(format)(r, g, b, a);
      const clears = () => {
        'use gpu';
        return cleared;
      };
      return { key, write: ((!colorOnly && write) || clears) as (...from: unknown[]) => unknown };
    });

  const fields = Vertex.propTypes as Record<string, d.AnyWgslData>;
  const own = shaded || cutout ? Object.keys(fields).filter((key) => key !== 'position') : [];
  const between: Values = {};
  for (const key of own) {
    const schema = fields[key];
    // Integers cross stages only flat
    between[key] =
      flat.includes(key) || /[ui](32)?$/.test(schema.type)
        ? d.interpolate('flat', schema as d.U32)
        : linear.includes(key)
          ? d.interpolate('linear', schema as d.F32)
          : schema;
  }
  if (moving) between.clip_now = between.clip_before = d.vec4f;

  const here = tgpu.fn(at);
  const previous = history.previously(here);
  const vertex = vertexShell({
    in: { vertexIndex: d.builtin.vertexIndex, instanceIndex: d.builtin.instanceIndex },
    out: {
      position: invariant ? d.invariant(d.builtin.position) : d.builtin.position,
      ...between,
    },
  })((input, Out) => {
    'use gpu';
    const corner = here(input.vertexIndex, input.instanceIndex);
    const out = Out();
    out.position = std.copy(corner.position);
    if (jitter !== undefined) out.position = jitter(corner.position);
    for (const key of tgpu.unroll(own)) out[key] = std.copy((corner as Record<string, never>)[key]);
    if (moving) {
      // Motion goes without the jitter, which would show as movement
      out.clip_now = std.copy(corner.position);
      out.clip_before = previous(input.vertexIndex, input.instanceIndex).position;
    }
    return out;
  }).$name('vertex');

  const stages = {
    vertex,
    ...(primitive && { primitive }),
    ...(deep && {
      depthStencil: {
        ...deep,
        ...(blend && { depthWriteEnabled: false }),
        ...shaders.depthStencil,
      },
    }),
    ...(multisample && {
      multisample: { ...multisample, ...(alphaToCoverage && { alphaToCoverageEnabled: true }) },
    }),
  };
  if (!shaded && !cutout) return stages;

  const constant = (bias.constant ?? 0) * (deep ? biasStep(deep.format) : 0);
  const slope = bias.slope ?? 0;
  const biased = constant !== 0 || slope !== 0;
  const fragment = fragmentShell({
    in: { position: d.builtin.position, ...between },
    out: shaded
      ? {
          ...Object.fromEntries(channels.map(({ key, format }) => [key, schemaOf(format)])),
          ...(depthOf && { fragDepth: d.builtin.fragDepth }),
          ...(sampleMask && { sampleMask: d.builtin.sampleMask }),
        }
      : d.Void,
  })((input, Out) => {
    'use gpu';
    const corner = Vertex() as d.Infer<V>;
    corner.position = std.copy(input.position);
    for (const key of tgpu.unroll(own)) (corner as Values)[key] = std.copy(input[key]);
    if (cutout !== undefined) {
      if (cutout(corner)) std.discard();
    }
    if (!shaded) return;

    const pixel = pixelOf(corner);
    const out = Out();
    if (colored) out.color = colorOf(pixel);
    if (moving) out.motion = d.vec4f(uvOf(input.clip_before) - uvOf(input.clip_now), 0, 0);
    for (const extra of tgpu.unroll(extras)) out[extra.key] = extra.write(colorOf(pixel), corner);
    if (depthOf !== undefined) {
      const deep = depthOf(pixel);
      out.fragDepth = biased ? raised(deep, d.f32(constant), d.f32(slope)) : deep;
    }
    if (sampleMask !== undefined) out.sampleMask = sampleMask(corner, pixel);
    return out;
  }).$name('fragment');
  if (!shaded) return { ...stages, fragment };

  return {
    ...stages,
    fragment,
    targets: Object.fromEntries(
      channels.map(({ key, format, blend: own, write }) => {
        const main = key === 'color';
        const blended = main ? blend : own;
        // A drawing that leaves an output out clears it, or keeps what is there when it blends
        const kept = !main && (colorOnly ? !!(blend ?? own) : !write && key !== 'motion');
        const mask = kept || writeMask === 0 ? 0 : main ? writeMask : undefined;
        return [
          key,
          {
            format,
            ...(blended && { blend: blended }),
            ...(mask !== undefined && { writeMask: mask }),
          },
        ];
      }),
    ),
  };
}
