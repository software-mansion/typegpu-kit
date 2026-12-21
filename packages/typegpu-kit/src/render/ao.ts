import * as bindings from '../bindings.ts';
import * as cameras from '../cameras.ts';
import * as passes from '../passes.ts';
import * as pipelines from '../pipelines.ts';
import * as targets from '../targets.ts';
import * as profiler from '../profiler.ts';
import { type Depth, type DepthInput, type SizeSource } from '../targets.ts';
import type { Accept, Inject, Produces } from '../inject.ts';
import { memo, passInto } from '../memo.ts';
import { onSettle, encoderOf, type Frame, type Outcome } from '../frames.ts';
import { octDecode, octEncode } from './shading.ts';
import {
  common,
  d,
  std,
  tgpu,
  type SampledFlag,
  type TgpuCommandEncoder,
  type TgpuRoot,
  type TgpuTexture,
  type TgpuUniform,
} from 'typegpu';

export const Settings = d.struct({
  /** Sets how far occluders count, in world units. */
  radius: d.f32,
  /** Raises visibility to this power. Higher values darken creases more. */
  power: d.f32,
});

export const defaults: d.Infer<typeof Settings> = {
  radius: 0.5,
  power: 2.2,
};

/** This type accepts the sampled `rg16float` target that `ao.normal` writes. */
export type Normal = TgpuTexture<{
  size: readonly number[];
  format: 'rg16float';
  sampleCount?: 1;
}> &
  SampledFlag;

/** This type is the `rg16float` texture holding visibility in red and eye distance in green. */
export type Occlusion = TgpuTexture<{ size: [number, number]; format: 'rg16float' }> & SampledFlag;

/** @hidden */
type NormalInput<T> = Accept<
  Produces<Normal> | undefined,
  T extends (...args: never[]) => unknown
    ? 'Pass a target or { output } instead of a function'
    : T extends { readonly output: unknown }
      ? T extends Produces<Normal>
        ? never
        : T extends { readonly spec: { readonly sampled: true } }
          ? 'Use a sampled single-sample rg16float target'
          : T extends { readonly spec: targets.Spec }
            ? "Add `sampled: true` to this target's spec"
            : 'Use a sampled single-sample rg16float target'
      : never
>;

export interface Options extends CommonOptions {
  /** Supplies the camera that drew `depth`. `ao.at` projects through it even in another pass. */
  readonly camera: cameras.View;
  /**
   * Supplies a sampled depth texture drawn before shading, such as a half-resolution prepass.
   * `record` reads it on every call. Its size sets the size of the occlusion.
   */
  readonly depth: Produces<Depth> & { readonly region?: SizeSource };
  /**
   * Supplies the texture written by the `ao.normal` output in the same pass as `depth`.
   * `record` reads it on every call. Default none, which takes normals from depth.
   */
  readonly normal?: Produces<Normal>;
  /**
   * Rotates samples across frames and blends with last frame's occlusion reprojected through
   * `camera`'s previous view, needing no TAA. Pass false for single-frame renders or cameras that
   * keep no previous view (`cameras.layered`, or `cameras.define` without `previous`). Default
   * true.
   */
  readonly temporal?: boolean;
}

export interface FromOptions extends CommonOptions {
  /** Active size in pixels. All UVs start at its top left. */
  readonly region: SizeSource;
  /**
   * Reads device depth.
   * @gpu
   */
  readonly depthAt: (uv: d.v2f) => number;
  /**
   * Returns a perspective view position with positive z away from the eye.
   * @gpu
   */
  readonly viewPosition: (uv: d.v2f, z: number) => d.v3f;
  /**
   * Returns positive eye distance, or zero for sky.
   * @gpu
   */
  readonly toEye: (z: number, uv: d.v2f) => number;
  /**
   * Converts the world-space reach to a radius in active pixels.
   * @gpu
   */
  readonly radiusPixels: (distance: number, uv: d.v2f, reach: number) => number;
  /**
   * Returns the view normal. Default reconstructed from depth.
   * @gpu
   */
  readonly normalAt?: (uv: d.v2f) => d.v3f;
  /** Supplies the readers. Default none. */
  readonly shared?: readonly bindings.Shareable[] | bindings.Shared;
}

interface CommonOptions {
  /** Sets the directions per pixel, 1 to 3, with 3 steps each way. Default 2. */
  readonly slices?: 1 | 2 | 3;
  /**
   * Selects the depth region from its top-left corner, such as `early.depth.region` when drawing below
   * full resolution. `record` reads it on every call. Default the whole depth.
   */
  readonly region?: SizeSource;
  /** Sets initial values over `defaults`. Default `defaults`, with radius 0.5 and power 2.2. */
  readonly settings?: Partial<d.InferInput<typeof Settings>>;
  /**
   * Controls whether `record` traces in the current frame. When false, the first submitted pass
   * clears `output` to full visibility and later ones record nothing. Skip the prepass yourself. The
   * textures and pipelines stay allocated. Default always.
   * @cpu
   */
  readonly enabled?: () => boolean;
}

export interface Ao extends Disposable {
  /**
   * Holds `defaults` with overrides from `settings`. Use `patch` to upload only the fields you
   * supply.
   */
  readonly settings: TgpuUniform<typeof Settings>;
  /**
   * Provides the occlusion at the depth's size, visibility in red and eye distance along the view
   * direction in green. A new depth size replaces the texture.
   */
  readonly output: Occlusion;
  /** Gives the region of `output` that `record` writes, matching the depth region. */
  readonly region: SizeSource;
  /** Share this texture with the passes that read visibility. */
  readonly part: bindings.AnyPart;
  /** Samples visibility at top-left active UV and positive eye distance. */
  readonly sampleAt: (uv: d.v2f, distance: number) => number;
  /** Fills `ao.at` for pipelines created from the configuration it is piped into. */
  inject(): Inject;
  /** Compiles the trace and denoise pipelines. Calling it is optional. */
  initAsync(compile?: pipelines.Compile): Promise<void>;
  /**
   * Records the trace and the denoise after the pass that draws `depth`, before the passes that
   * shade, into a frame's encoder, read at the call, or into an encoder. Optional timer writes
   * measure both passes. When disabled, it writes no timestamps, so use a profiler timer around
   * it only while `enabled` is true.
   */
  record(target: Frame | TgpuCommandEncoder, options?: profiler.Timed): void;
  /**
   * Drops accumulated temporal history on the next `record`, for example after a camera cut or a
   * settings change. Does nothing when `temporal` is false.
   */
  reset(): void;
  /** Destroys the textures and the frame sequence. */
  destroy(): void;
}

const State = d.struct({
  /** Measures the drawn region in texels. */
  region: d.vec2f,
  /** A value of 1 permits blending with the previous frame's history. */
  valid: d.u32,
  /** Counts frames for `temporal`, cycling through `FRAMES`. */
  frame: d.u32,
});

const FRAME_OFFSET = d.memoryLayoutOf(State, (s) => s.frame).offset;
/** Frames before `temporal` repeats its directions, two full cycles of the 3 × 3 strata. */
const FRAMES = 18;
/** Share of the current frame blended into accumulated history under `temporal`. */
const HISTORY_BLEND = 0.125;
/** Steps on each side of a slice. */
const STEPS = 3;
/** XeGTAO's defaults: the radius multiplier, the falloff range and the closest sample in texels. */
const REACH = 1.457;
const FALLOFF = 0.615;
const CLOSEST = 1.3;
/** Eye distances within this share of the distance count as the same surface in `bilateral`. */
const SAME = 0.03;
/** Tighter slope-adjusted surface tolerance for the 3 × 3 denoise. */
const DENOISE_SAME = 0.01;
/** Maximum single-step depth share where the mirror-pair second difference may bridge a slope. */
const DENOISE_CAP = 0.07;
/** Largest finite eye distance stored in `rg16float`, safely below half-float overflow (65 504). */
const MAX_DISTANCE = 65000;
/** Rounds a size source dimension up to whole pixels, matching `targets.ts`. */
const whole = (size: number) => Math.max(1, Math.ceil(size - 1e-6));
const GOLDEN = 0.6180339887498949;
/** R2 quasi-random multipliers for temporal sub-stratum rotation and radial shift. */
const R2_A = 0.7548776662466927;
const R2_B = 0.5698402909980532;
/** Opposite neighbour pairs for the mirror-pair slope-aware denoise. */
const PAIRS = [
  [1, 0],
  [0, 1],
  [1, 1],
  [1, -1],
] as const;
/** The `ao.normal` clear value, outside the octahedral square, marks a missing normal. */
const UNWRITTEN = 4;
const HALF_PI = Math.PI / 2;
/** Full visibility at no distance, which `ao.at` matches nowhere. */
const OPEN: GPUColor = [1, 0, 0, 0];

/** Weighs a stored eye distance against another: 1 within `SAME`, 0 beyond twice that. */
const sameSurface = (stored: number, distance: number) => {
  'use gpu';
  return std.saturate(2 - std.abs(stored - distance) / std.max(std.abs(distance) * SAME, 1e-4));
};

/** Holds what `ao.at` reads, shared with the pipelines that shade. */
const shown = /* @__PURE__ */ bindings.layout({
  occlusion: { texture: d.texture2d(d.f32) },
});

const missingAo = /* @__PURE__ */ tgpu.comptime((): never => {
  throw new Error('Share the occlusion (`shared: [occlusion]`) before reading `ao.at`.');
});
const occlusionAt = /* @__PURE__ */ tgpu.slot<(position: d.v3f) => number>((_position) => {
  'use gpu';
  return missingAo();
});
const Facing = d.struct({ normal: d.vec3f });

/**
 * This output writes the vertex `normal`, as `instances.Corner` carries it, into an `rg16float`
 * target for `ao.create`'s `normal`. It stores the world normal folded onto an octahedron.
 * Where nothing drew, occlusion takes normals from depth.
 */
export const normal = /* @__PURE__ */ passes.output(d.vec2f, {
  clear: d.vec2f(UNWRITTEN),
  varyings: Facing,
  vary: (corner: { readonly normal: d.v3f }) => {
    'use gpu';
    return Facing({ normal: corner.normal });
  },
  write: (_pixel: unknown, facing) => {
    'use gpu';
    const len2 = std.dot(facing.normal, facing.normal);
    if (!(len2 > 1e-12)) return d.vec2f(UNWRITTEN);
    return octEncode(facing.normal * std.inverseSqrt(len2));
  },
});

/**
 * Returns the visibility of sky light at a world position, from 0 in a closed crease to 1 in the
 * open. It projects the position through the occlusion's `camera` (or the calling pipeline's
 * `cameras.current` for `ao.from`) and blends the 4 nearest texels whose eye distance matches.
 * Where none matches, or outside the prepass frustum, it returns 1. Call it from shading, such as
 * an `ambient` hook, in a description that shares the occlusion's part.
 */
export const at = (position: d.v3f) => {
  'use gpu';
  return occlusionAt.$(position);
};

/**
 * A point in view space, x right, y up and z away from the eye, at a pixel centre. `project`
 * maps a pixel to x and y at a clip w of 1, scales in xy and offsets in zw, and `w` holds the
 * clip w at the eye and its change with distance, so x and y grow with distance under
 * perspective and stay fixed under orthographic projection.
 */
const placed = (pixel: d.v2f, distance: number, project: d.v4f, w: d.v2f) => {
  'use gpu';
  return d.vec3f((pixel * project.xy + project.zw) * (w.x + distance * w.y), distance);
};

const traceLayout = tgpu.bindGroupLayout({ depth: { texture: d.textureDepth2d() } });
const facingLayout = tgpu.bindGroupLayout({
  depth: { texture: d.textureDepth2d() },
  normal: { texture: d.texture2d(d.f32) },
});
const denoiseLayout = tgpu.bindGroupLayout({ raw: { texture: d.texture2d(d.f32) } });
const temporalDenoiseLayout = tgpu.bindGroupLayout({
  raw: { texture: d.texture2d(d.f32) },
  history: { texture: d.texture2d(d.f32) },
});

/**
 * Creates ground-truth ambient occlusion (GTAO) from a depth texture drawn before shading. As
 * Jimenez and others describe it in 2016, a trace walks `slices` directions per pixel with 3 steps
 * each way and XeGTAO's falloff, and a denoise blurs 3 × 3 pixels of the same surface and, by
 * default, accumulates across frames through the camera's previous view. Shading reads the result
 * through `ao.at`, usually in an `ambient` hook that scales `material.occlusion` before calling
 * `shading.hemisphere`, in a description that shares the occlusion's part.
 *
 * @injects hook the visibility sampler for `ao.at`
 * @binds 0 storage, 1 uniform: `ao.at` and `sampleAt` read the active region from the state uniform
 * @binds 0 storage, 2 uniform: `ao.at` in a pass whose camera differs from the occlusion's also binds the occlusion's camera
 * @allocates on resize: two or three textures for a new depth size and the bind groups of its passes; so
 * does a new depth or normal texture
 * @owns targets, bindings with shared parts, 2 or 3 buffers, 2 pipelines, 2 bind groups: the raw,
 * denoised and, with `temporal`, previous occlusion; the settings, the region and frame state, and
 * with `temporal` the frame indices; the trace and the denoise, with a group each
 * @records `record` after the pass that draws `depth`, before the passes that shade; with
 * `temporal`, a texture copy keeps history and a buffer copy advances the frame. While disabled,
 * one pass clears the output.
 * @param options.camera the camera that drew `depth`, which `ao.at` also projects through
 * @param options.depth the depth drawn before shading, read at every `record`
 * @param options.normal normals from `ao.normal` drawn with `depth`, read at every `record`
 * @param options.region the part of the depth that holds the picture, read at every `record`
 * @returns occlusion you record every frame and destroy
 */
export function create<D, N = undefined>(
  root: TgpuRoot,
  options: {
    readonly [K in keyof Options]: K extends 'depth'
      ? D & DepthInput<D>
      : K extends 'normal'
        ? N & NormalInput<N>
        : Options[K];
  },
): Ao;
export function create(root: TgpuRoot, options: Options): Ao {
  return make(root, options, options.camera);
}

/**
 * Traces occlusion from your own depth and projection functions.
 *
 * @returns occlusion you record every frame and destroy
 */
export function from(root: TgpuRoot, options: FromOptions): Ao {
  return make(root, options);
}

function make(root: TgpuRoot, options: Options | FromOptions, view?: cameras.View): Ao {
  const custom = 'depthAt' in options ? options : undefined;
  const depth = 'depth' in options ? options.depth : undefined;
  const normals = 'normal' in options ? options.normal : undefined;
  const temporal = 'depth' in options && (options.temporal ?? true);
  const { slices = 2 } = options;
  const active = options.region ?? depth?.region;
  const shared =
    custom?.shared &&
    ('inject' in custom.shared
      ? custom.shared
      : custom.shared.length
        ? bindings.share(root, custom.shared)
        : undefined);
  const { enabled = () => true } = options;
  if (![1, 2, 3].includes(slices)) {
    throw new RangeError(`The occlusion takes 1 to 3 slices, got ${slices}.`);
  }
  const facing = normals !== undefined;
  const pictures = facing ? facingLayout : traceLayout;

  // The depth as `record` or `output` last took it, which the occlusion follows
  let current: Depth | undefined;
  const full: SizeSource = custom?.region ?? {
    get width() {
      return current!.props.size[0];
    },
    get height() {
      return current!.props.size[1] ?? 1;
    },
  };

  const maps = targets.create(root, full, {
    raw: { format: 'rg16float', sampled: true },
    occlusion: { format: 'rg16float', sampled: true },
    ...(temporal ? { kept: { format: 'rg16float', sampled: true } } : {}),
  });
  const settings = root.createUniform(Settings, { ...defaults, ...options.settings });
  const state = root.createUniform(State);
  const sequence = temporal
    ? root.createBuffer(
        d.arrayOf(d.u32, FRAMES),
        Array.from({ length: FRAMES }, (_, i) => i),
      )
    : undefined;
  const part = shown.bind(
    { occlusion: maps.occlusion },
    'Share the occlusion texture before creating pipelines that read `ao.at`.',
  );
  const bilateral = (uv: d.v2f, distance: number) => {
    'use gpu';
    const region = state.$.region;
    const texel = uv * region - 0.5;
    // Keep a half-texel apron so TAA-jittered and MSAA edge fragments still read the border texel
    if (
      !(distance > 0) ||
      !(region.x >= 1 && region.y >= 1) ||
      texel.x < -1 ||
      texel.y < -1 ||
      texel.x > region.x ||
      texel.y > region.y
    ) {
      return d.f32(1);
    }
    const corner = std.floor(texel);
    const f = texel - corner;
    const last = d.vec2i(region) - 1;

    let sum = d.f32(0);
    let total = d.f32(0);
    for (const y of tgpu.unroll([0, 1])) {
      for (const x of tgpu.unroll([0, 1])) {
        const near = std.clamp(d.vec2i(corner) + d.vec2i(x, y), d.vec2i(), last);
        const stored = std.textureLoad(part.$.occlusion, near, 0).xy;
        const across = (x === 1 ? f.x : 1 - f.x) * (y === 1 ? f.y : 1 - f.y);
        const weight = std.select(d.f32(0), across * sameSurface(stored.y, distance), stored.y > 0);
        sum += stored.x * weight;
        total += weight;
      }
    }

    if (total < 1e-4) return d.f32(1);
    return sum / total;
  };

  const projectAt = (position: d.v3f) => {
    'use gpu';
    const eye = cameras.current.$;
    const clip = cameras.toClip(position);
    if (!(clip.w > 0 && clip.z >= 0 && clip.z <= clip.w)) return d.f32(1);

    const uv = (clip.xy / clip.w) * d.vec2f(0.5, -0.5) + 0.5;
    return bilateral(uv, std.dot(position - eye.position, cameras.forwardOf(eye)));
  };
  const seen = view ? tgpu.fn([d.vec3f], d.f32)(projectAt).pipe(view.inject()) : projectAt;

  const uvAt = (pixel: d.v2i) => {
    'use gpu';
    const size = state.$.region;
    return (std.clamp(d.vec2f(pixel), d.vec2f(), size - 1) + 0.5) / size;
  };

  const depthAt = (pixel: d.v2i) => {
    'use gpu';
    if (custom !== undefined) return custom.depthAt(uvAt(pixel));
    const last = d.vec2i(state.$.region) - 1;
    return std.textureLoad(pictures.$.depth, std.clamp(pixel, d.vec2i(), last), 0);
  };

  /** View position in `xyz` and validity (`1` for solid surface, `0` for sky or out of range) in `w`. */
  const validPointAt = (pixel: d.v2i, project: d.v4f, w: d.v2f) => {
    'use gpu';
    const size = d.vec2i(state.$.region);
    if (pixel.x < 0 || pixel.y < 0 || pixel.x >= size.x || pixel.y >= size.y) {
      return d.vec4f(0, 0, 0, 0);
    }
    const z = depthAt(pixel);
    if (custom !== undefined) {
      const uv = uvAt(pixel);
      const dist = custom.toEye(z, uv);
      if (!(dist > 0 && dist <= MAX_DISTANCE)) return d.vec4f(0, 0, 0, 0);
      return d.vec4f(custom.viewPosition(uv, z), 1);
    }
    if (cameras.reversed.$ ? z <= 0 : z >= 1) return d.vec4f(0, 0, 0, 0);
    const dist = cameras.distanceOf(cameras.current.$, z);
    if (!(dist > 0 && dist <= MAX_DISTANCE)) return d.vec4f(0, 0, 0, 0);
    return d.vec4f(placed(d.vec2f(pixel) + 0.5, dist, project, w), 1);
  };

  /** The normal from the valid neighbour on each axis whose depth is nearer the centre's. */
  const fromDepth = (pixel: d.v2i, center: d.v3f, toEye: d.v3f, project: d.v4f, w: d.v2f) => {
    'use gpu';
    const left = validPointAt(pixel - d.vec2i(1, 0), project, w);
    const right = validPointAt(pixel + d.vec2i(1, 0), project, w);
    const above = validPointAt(pixel - d.vec2i(0, 1), project, w);
    const below = validPointAt(pixel + d.vec2i(0, 1), project, w);
    if ((left.w < 0.5 && right.w < 0.5) || (above.w < 0.5 && below.w < 0.5)) {
      return d.vec3f(toEye);
    }

    const rightward =
      left.w < 0.5 || (right.w > 0.5 && std.abs(right.z - center.z) < std.abs(center.z - left.z));
    const downward =
      above.w < 0.5 || (below.w > 0.5 && std.abs(below.z - center.z) < std.abs(center.z - above.z));
    const across = std.select(center - left.xyz, right.xyz - center, rightward);
    const down = std.select(center - above.xyz, below.xyz - center, downward);
    const face = std.cross(across, down);
    const len2 = std.dot(face, face);
    if (!(len2 > 1e-20)) return d.vec3f(toEye);
    return face * std.inverseSqrt(len2);
  };

  const normalAt = (pixel: d.v2i, center: d.v3f, toEye: d.v3f, project: d.v4f, w: d.v2f) => {
    'use gpu';
    if (custom !== undefined && custom.normalAt !== undefined) return custom.normalAt(uvAt(pixel));
    if (facing) {
      const folded = std.textureLoad(facingLayout.$.normal, pixel, 0).xy;
      if (folded.x < UNWRITTEN / 2) {
        const world = octDecode(folded);
        const eye = cameras.current.$;
        return d.vec3f(
          std.dot(world, eye.right),
          std.dot(world, eye.up),
          std.dot(world, cameras.forwardOf(eye)),
        );
      }
    }
    return fromDepth(pixel, center, toEye, project, w);
  };

  /**
   * The cosine of the horizon a sample gives, eased to the lowest one by XeGTAO's falloff, the
   * reach and one over its falloff range in `falloff`.
   */
  const horizonOf = (
    sample: d.v2f,
    center: d.v3f,
    toEye: d.v3f,
    facingAt: d.v3f,
    low: number,
    project: d.v4f,
    w: d.v2f,
    falloff: d.v2f,
  ) => {
    'use gpu';
    // A sample off the region or on sky sees nothing, so leave the horizon low before dividing
    const hit = validPointAt(d.vec2i(std.floor(sample)), project, w);
    if (hit.w < 0.5) return d.f32(low);
    const delta = hit.xyz - center;
    const length = std.length(delta);
    // Reject samples on or below the tangent plane (off-slice integer rounding on grazing planes)
    if (length <= 1e-6 || length >= falloff.x || std.dot(delta, facingAt) <= length * 2e-3) {
      return d.f32(low);
    }
    const weight = std.saturate((falloff.x - length) * falloff.y);
    return std.mix(low, std.dot(delta / length, toEye), weight);
  };

  const trace = tgpu.fragmentFn({
    in: { position: d.builtin.position },
    out: d.vec4f,
  })(({ position }) => {
    'use gpu';
    const pixel = d.vec2i(position.xy);
    const z = depthAt(pixel);
    const uv = position.xy / state.$.region;
    let project = d.vec4f();
    let w = d.vec2f();
    let distance = d.f32();
    let center = d.vec3f();
    let toEye = d.vec3f();
    const reach = settings.$.radius * REACH;
    let spread = d.f32();
    let clipW = d.f32(1);
    if (custom !== undefined) {
      distance = custom.toEye(z, uv);
      if (!(distance > 0 && distance <= MAX_DISTANCE)) return d.vec4f(1, 0, 0, 0);
      center = custom.viewPosition(uv, z);
      toEye = std.normalize(center * -1);
      spread = custom.radiusPixels(distance, uv, reach);
    } else {
      if (cameras.reversed.$ ? z <= 0 : z >= 1) return d.vec4f(1, 0, 0, 0);
      const eye = cameras.current.$;
      const lens = cameras.lensOf(eye);
      w = d.vec2f(
        (eye.viewProjection * d.vec4f(eye.position, 1)).w,
        (eye.viewProjection * d.vec4f(cameras.forwardOf(eye), 0)).w,
      );
      distance = cameras.distanceOf(eye, z);
      if (!(distance > 0 && distance <= MAX_DISTANCE)) return d.vec4f(1, 0, 0, 0);
      const scale = d.vec2f(2, -2) / (lens * state.$.region);
      project = d.vec4f(scale, d.vec2f(-1, 1) / lens);
      center = placed(position.xy, distance, project, w);
      toEye = std.select(d.vec3f(0, 0, -1), std.normalize(center * -1), w.y > 0);
      clipW = w.x + distance * w.y;
      spread = reach / (clipW * std.min(std.abs(scale.x), std.abs(scale.y)));
    }
    if (!(reach > 0)) return d.vec4f(1, distance, 0, 0);
    const facingAt = normalAt(pixel, center, toEye, project, w);
    const falloff = d.vec2f(reach, 1 / (FALLOFF * reach));

    // Graeco-Latin 3 × 3 rank-1 lattice: every row and column covers all three thirds of a slice
    const px = d.u32(position.x);
    const py = d.u32(position.y);
    const rank = 3 * ((px + py) % 3) + ((px + 2 * py) % 3);
    let turn = (d.f32(rank) + 0.5) / 9;
    let jitter = std.fract(d.f32(rank) * GOLDEN);
    if (temporal) {
      const f = state.$.frame;
      const slot = (rank + 4 * f) % 9;
      turn = (d.f32(slot) + std.fract(0.5 + d.f32(f) * R2_A)) / 9;
      jitter = std.fract(d.f32(slot) * GOLDEN + d.f32(f) * R2_B);
    }

    // Orthonormal tangent basis around `toEye`, so slice azimuths stay uniform off axis
    const u = std.normalize(d.vec3f(-toEye.z, 0, toEye.x));
    const v = std.cross(u, toEye);
    const invVz = 1 / std.min(toEye.z, -1e-4);

    let visSum = d.f32(0);
    let openSum = d.f32(0);
    for (const slice of tgpu.unroll(std.range(slices))) {
      const phi = ((slice + turn) / slices) * Math.PI;
      const tangent = u * std.cos(phi) + v * std.sin(phi);
      // Perspective-stretched intersection of the slice plane with the image plane
      const screenDir = tangent.xy - toEye.xy * (tangent.z * invVz);
      let omega = d.vec2f();
      if (custom !== undefined) {
        omega = d.vec2f(screenDir.x, -screenDir.y) * spread;
      } else {
        omega = (screenDir / (project.xy * clipW)) * reach;
      }

      const a = std.dot(facingAt, toEye);
      const b = std.dot(facingAt, tangent);
      const projectedLength = std.length(d.vec2f(a, b));
      const cosNormal = std.saturate(a / std.max(projectedLength, 1e-6));
      const n = std.select(d.f32(-1), d.f32(1), b >= 0) * std.acos(cosNormal);
      const openArc = projectedLength * (cosNormal + n * std.sin(n));
      openSum += openArc;

      const sliceSpread = std.length(omega);
      if (sliceSpread < CLOSEST) {
        visSum += openArc;
      } else {
        const closest = CLOSEST / sliceSpread;
        const low0 = std.cos(n + HALF_PI);
        const low1 = std.cos(n - HALF_PI);
        let horizon0 = d.f32(low0);
        let horizon1 = d.f32(low1);
        for (const step of tgpu.unroll(std.range(STEPS))) {
          // Offset each step along the golden-ratio sequence, as XeGTAO does
          const shift = std.fract(jitter + (slice + step * STEPS) * GOLDEN);
          const s = ((step + shift) / STEPS) * ((step + shift) / STEPS) + closest;
          const offset = std.round(omega * s);
          const ahead = position.xy + offset;
          const behind = position.xy - offset;
          horizon0 = std.max(
            horizon0,
            horizonOf(ahead, center, toEye, facingAt, low0, project, w, falloff),
          );
          horizon1 = std.max(
            horizon1,
            horizonOf(behind, center, toEye, facingAt, low1, project, w, falloff),
          );
        }

        const h0 = n + std.max(-std.acos(std.clamp(horizon1, -1, 1)) - n, -HALF_PI);
        const h1 = n + std.min(std.acos(std.clamp(horizon0, -1, 1)) - n, HALF_PI);
        const arc0 = (cosNormal + 2 * h0 * std.sin(n) - std.cos(2 * h0 - n)) / 4;
        const arc1 = (cosNormal + 2 * h1 * std.sin(n) - std.cos(2 * h1 - n)) / 4;
        visSum += projectedLength * (arc0 + arc1);
      }
    }

    // Normalize by the slices' unoccluded arcs and fade small screen radii towards 1
    let rawVis = d.f32(1);
    if (openSum > 1e-6) rawVis = visSum / openSum;
    const visibility = std.mix(rawVis, 1, std.saturate((10 - spread) / 100) * 0.5);
    return d.vec4f(visibility, distance, 0, 0);
  });

  const denoisePictures = temporal ? temporalDenoiseLayout : denoiseLayout;
  const denoise = tgpu.fragmentFn({
    in: { position: d.builtin.position },
    out: d.vec4f,
  })(({ position }) => {
    'use gpu';
    const pixel = d.vec2i(position.xy);
    const region = state.$.region;
    const last = d.vec2i(region) - 1;
    const middle = std.textureLoad(denoisePictures.$.raw, pixel, 0).xy;
    if (!(middle.y > 0)) return d.vec4f(1, 0, 0, 0);

    const tol = std.max(std.abs(middle.y) * DENOISE_SAME, 1e-4);
    const cap = std.max(std.abs(middle.y) * DENOISE_CAP, 1e-4);
    let sum = d.f32(middle.x);
    let total = d.f32(1);
    let rawMin = d.f32(middle.x);
    let rawMax = d.f32(middle.x);
    // Weigh opposite pairs by their second difference so grazing flat planes stay smooth
    // while depth steps reject tightly without reading normals
    for (const pair of tgpu.unroll(PAIRS)) {
      const step = d.vec2i(pair[0], pair[1]);
      const posA = pixel + step;
      const posB = pixel - step;
      const inA = posA.x >= 0 && posA.y >= 0 && posA.x <= last.x && posA.y <= last.y;
      const inB = posB.x >= 0 && posB.y >= 0 && posB.x <= last.x && posB.y <= last.y;
      const tapA = std.textureLoad(denoisePictures.$.raw, std.clamp(posA, d.vec2i(), last), 0).xy;
      const tapB = std.textureLoad(denoisePictures.$.raw, std.clamp(posB, d.vec2i(), last), 0).xy;
      const okA = inA && tapA.y > 0;
      const okB = inB && tapB.y > 0;
      const diffA = std.abs(tapA.y - middle.y);
      const diffB = std.abs(tapB.y - middle.y);
      const second = std.abs(tapA.y + tapB.y - 2 * middle.y);
      const useSecond = okA && okB && diffA < cap && diffB < cap;
      const errA = std.select(diffA, std.min(diffA, second), useSecond);
      const errB = std.select(diffB, std.min(diffB, second), useSecond);
      const wA = std.select(d.f32(0), std.saturate(2 - errA / tol), okA);
      const wB = std.select(d.f32(0), std.saturate(2 - errB / tol), okB);
      sum += tapA.x * wA + tapB.x * wB;
      total += wA + wB;
      if (temporal) {
        if (wA > 0.25) {
          rawMin = std.min(rawMin, tapA.x);
          rawMax = std.max(rawMax, tapA.x);
        }
        if (wB > 0.25) {
          rawMin = std.min(rawMin, tapB.x);
          rawMax = std.max(rawMax, tapB.x);
        }
      }
    }

    const power = settings.$.power;
    const open = std.pow(std.saturate(sum / total), power);
    let result = d.f32(open);
    if (temporal && state.$.valid === 1) {
      const eye = cameras.current.$;
      const ndc = (position.xy / region) * d.vec2f(2, -2) + d.vec2f(-1, 1);
      const ray = cameras.rayOf(eye, ndc);
      const world =
        ray.origin + ray.direction * (middle.y / std.dot(ray.direction, cameras.forwardOf(eye)));

      const before = cameras.previous.$;
      const prevClip = before.viewProjection * d.vec4f(world, 1);
      const prevDist = std.dot(world - before.position, cameras.forwardOf(before));
      let histSum = d.f32(0);
      let histTotal = d.f32(0);
      if (prevClip.w > 0 && prevClip.z >= 0 && prevClip.z <= prevClip.w && prevDist > 0) {
        const prevUv = (prevClip.xy / prevClip.w) * d.vec2f(0.5, -0.5) + 0.5;
        if (prevUv.x >= 0 && prevUv.y >= 0 && prevUv.x <= 1 && prevUv.y <= 1) {
          const texel = prevUv * region - 0.5;
          const corner = std.floor(texel);
          const f = texel - corner;
          for (const y of tgpu.unroll([0, 1])) {
            for (const x of tgpu.unroll([0, 1])) {
              const near = d.vec2i(corner) + d.vec2i(x, y);
              const inside = near.x >= 0 && near.y >= 0 && near.x <= last.x && near.y <= last.y;
              const stored = std.textureLoad(
                temporalDenoiseLayout.$.history,
                std.clamp(near, d.vec2i(), last),
                0,
              ).xy;
              const across = (x === 1 ? f.x : 1 - f.x) * (y === 1 ? f.y : 1 - f.y);
              const weight = std.select(
                d.f32(0),
                across * sameSurface(stored.y, prevDist),
                inside && stored.y > 0,
              );
              histSum += stored.x * weight;
              histTotal += weight;
            }
          }
        }
      }

      if (histTotal > 0.05) {
        const prior = histSum / histTotal;
        // Reject non-finite history (`!(prior >= 0)`) and clamp to the current 3 × 3 surface band
        if (prior >= 0) {
          const low = std.min(open, std.pow(std.saturate(rawMin), power));
          const high = std.max(open, std.pow(std.saturate(rawMax), power));
          result = std.mix(std.clamp(prior, low, high), open, HISTORY_BLEND);
        }
      }
    }
    return d.vec4f(std.max(result, 0.03), middle.y, 0, 0);
  });

  const configured = view ? root.pipe(view.inject()) : shared ? root.pipe(shared.inject()) : root;
  const traced = configured.createRenderPipeline({
    vertex: common.fullScreenTriangle,
    fragment: trace,
    targets: { format: 'rg16float' },
  });
  const denoised = (temporal && view ? root.pipe(view.inject()) : root).createRenderPipeline({
    vertex: common.fullScreenTriangle,
    fragment: denoise,
    targets: { format: 'rg16float' },
  });

  // Keep each bind group on its pipeline so recording only sets the pipeline on the pass
  const tracing = memo((deep: Depth, faced: Normal | undefined) => {
    const sampled = deep.createView(d.textureDepth2d());
    const group = faced
      ? root.createBindGroup(facingLayout, { depth: sampled, normal: faced })
      : root.createBindGroup(traceLayout, { depth: sampled });
    return traced.with(group);
  });
  const denoising = memo((raw: TgpuTexture & SampledFlag, kept?: TgpuTexture & SampledFlag) =>
    denoised.with(
      kept
        ? root.createBindGroup(temporalDenoiseLayout, { raw, history: kept })
        : root.createBindGroup(denoiseLayout, { raw }),
    ),
  );
  const into = passInto(OPEN);

  const written = { width: 0, height: 0, valid: -1 };
  const copyFrom = { texture: null! as GPUTexture };
  const copyTo = { texture: null! as GPUTexture };
  const copyExtent: [number, number] = [0, 0];
  // Whether a disabled occlusion cleared its output, which a resize replaces
  let cleared = false;
  let fresh = true;
  let index = 0;
  let previousIndex = 0;
  let previousClear = false;
  const settle = (outcome: Outcome) => {
    if (outcome === 'discarded') {
      index = previousIndex;
      cleared = previousClear;
      // A discarded frame wrote no history while cameras may have moved on, so reseed
      fresh = true;
    }
  };
  const measure = () => {
    const fullW = whole(full.width);
    const fullH = whole(full.height);
    const width = Math.min(fullW, whole(active?.width ?? fullW));
    const height = Math.min(fullH, whole(active?.height ?? fullH));
    const resized = width !== written.width || height !== written.height;
    if (resized) fresh = true;
    const valid = temporal && !fresh ? 1 : 0;
    if (resized || valid !== written.valid) {
      if (resized) state.patch({ region: d.vec2f(width, height), valid });
      else state.patch({ valid });
      written.width = width;
      written.height = height;
      written.valid = valid;
    }
    fresh = false;
  };
  const follow = () => {
    current = depth?.output;
    if (!maps.fit()) return;
    cleared = false;
    fresh = true;
  };

  const destroy = () => {
    maps.destroy();
    sequence?.destroy();
  };

  const occluded: Ao = {
    settings,

    get output() {
      follow();
      return maps.occlusion.output;
    },

    region: {
      get width() {
        return written.width;
      },

      get height() {
        return written.height;
      },
    },

    part,

    sampleAt: bilateral,
    inject: () => (cfg) => cfg.with(occlusionAt, seen),

    initAsync: (compile = pipelines.compile) => compile([traced, denoised]),

    reset() {
      if (temporal) fresh = true;
    },

    record(target, timing) {
      follow();
      const off = !enabled();
      if (off && cleared && !timing?.timestampWrites) return;
      const encoder = encoderOf(target);
      if (sequence || off !== cleared) {
        previousIndex = index;
        previousClear = cleared;
        onSettle(target, settle);
      }
      if (off) {
        if (!cleared) {
          encoder.beginRenderPass(into(maps.occlusion.view)).end();
        }
        cleared = true;
        fresh = true;
        if (timing?.timestampWrites) profiler.untimedFrame(encoder, timing.timestampWrites);
        return;
      }
      cleared = false;
      measure();
      const { opening, closing } = profiler.split(timing?.timestampWrites);
      const below = written.width < whole(full.width) || written.height < whole(full.height);

      const tracePass = encoder.beginRenderPass(into(maps.raw.view, opening));
      if (below) tracePass.setViewport(0, 0, written.width, written.height, 0, 1);
      shared?.bind(tracePass);
      tracePass.setPipeline(current ? tracing(current, normals?.output) : traced);
      tracePass.draw(3);
      tracePass.end();

      const denoisePass = encoder.beginRenderPass(into(maps.occlusion.view, closing));
      if (below) denoisePass.setViewport(0, 0, written.width, written.height, 0, 1);
      denoisePass.setPipeline(denoising(maps.raw.output, maps.kept?.output));
      denoisePass.draw(3);
      denoisePass.end();

      if (maps.kept) {
        copyFrom.texture = root.unwrap(maps.occlusion.output);
        copyTo.texture = root.unwrap(maps.kept.output);
        copyExtent[0] = written.width;
        copyExtent[1] = written.height;
        root.unwrap(encoder).copyTextureToTexture(copyFrom, copyTo, copyExtent);
      }
      if (!sequence) return;
      // Copy the next frame index through the encoder to avoid a CPU write each frame
      index = (index + 1) % FRAMES;
      root
        .unwrap(encoder)
        .copyBufferToBuffer(
          root.unwrap(sequence),
          index * d.sizeOf(d.u32),
          root.unwrap(state.buffer),
          FRAME_OFFSET,
          d.sizeOf(d.u32),
        );
    },

    destroy,
    [Symbol.dispose]: destroy,
  };
  return occluded;
}
