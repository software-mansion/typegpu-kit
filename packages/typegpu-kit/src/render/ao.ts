import type * as bindings from '../bindings.ts';
import * as cameras from '../cameras.ts';
import { encoderOf, type Frame } from '../frames.ts';
import type { Accept, Inject, Produces } from '../inject.ts';
import { clearOnce, passInto } from '../memo.ts';
import * as passes from '../passes.ts';
import * as pipelines from '../pipelines.ts';
import * as profiler from '../profiler.ts';
import * as targets from '../targets.ts';
import type { Depth, DepthInput, SizeSource } from '../targets.ts';
import { CORNERS, createScreen, overlap, type Normal } from './screen.ts';
import { occlusion, octEncode } from './shading.ts';
import { UNWRITTEN } from './shared.ts';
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

export type { Normal } from './screen.ts';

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

export interface Options {
  /** Supplies the camera that drew `depth`. Shading reads through it even in another view. */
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
   * Selects the part of the depth that holds the picture, from its top-left corner. `record` reads
   * it on every call. Default the region of `depth`, else all of it.
   */
  readonly region?: SizeSource;
  /** Sets the directions per pixel, 1 to 3, with 3 steps each way. Default 2. */
  readonly slices?: 1 | 2 | 3;
  /**
   * Turns the directions every frame and blends each frame with the last, moved as `camera` moved.
   * Pass false for single-frame renders or cameras that keep no previous view (`cameras.layered`,
   * or `cameras.define` without `previous`). Default true.
   */
  readonly temporal?: boolean;
  /** Sets initial values over `defaults`. Default `defaults`, with radius 0.5 and power 2.2. */
  readonly settings?: Partial<d.InferInput<typeof Settings>>;
  /**
   * Turns the occlusion on or off, read at every `record`. While off, the first `record` clears
   * `output` to full visibility and later ones record nothing. Skip the prepass yourself. Default
   * always on.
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
   * direction in green. It alternates between two textures, which a new depth size replaces.
   */
  readonly output: Occlusion;
  /** Gives the part of `output` that the last `record` wrote. */
  readonly region: SizeSource;
  /** Share this texture with the passes that shade. */
  readonly part: bindings.AnyPart;
  /**
   * Returns the visibility of sky light at a world position, from 0 in a closed crease to 1 in the
   * open and wherever `camera` saw no such surface.
   * @gpu
   */
  readonly at: (position: d.v3f) => number;
  /** Fills `shading.occlusion` with `at`. A description that shares the occlusion does the same. */
  inject(): Inject;
  /** Compiles the trace and denoise pipelines. Calling it is optional. */
  initAsync(compile?: pipelines.Compile): Promise<void>;
  /**
   * Records the trace and the denoise after the pass that draws `depth`, before the passes that
   * shade. Optional timer writes measure both passes. When disabled, it writes no timestamps.
   */
  record(target: Frame | TgpuCommandEncoder, options?: profiler.Timed): void;
  /** Forgets the last frames on the next `record`, for example after a camera cut. */
  reset(): void;
  /** Destroys the textures. */
  destroy(): void;
}

/** Steps on each side of a slice. */
const STEPS = 3;
/** XeGTAO's radius multiplier, falloff range and closest sample in texels. */
const REACH = 1.457;
const FALLOFF = 0.615;
const CLOSEST = 1.3;
/** Multipliers of low-discrepancy sequences, one for steps and two for frames. */
const GOLDEN = 0.6180339887498949;
const R2 = [0.7548776662466927, 0.5698402909980532] as const;
/** Frames before the directions repeat, twice through the nine starts. */
const FRAMES = 18;
/** Pixels whose distances differ by less than this share are one surface, to shading and to the blur. */
const SAME = 0.03;
const BLUR_SAME = 0.01;
/** Neighbours further off than this share are not on one slope. */
const STEEP = 0.07;
/** Opposite neighbours of a pixel, by the step to one of them. */
const PAIRS = [d.vec2i(1, 0), d.vec2i(0, 1), d.vec2i(1, 1), d.vec2i(1, -1)];
/** Each frame counts for this much of the mean. */
const BLEND = 0.125;
/** No crease is darker, as light also bounces into it. */
const DARKEST = 0.03;
/** Half floats hold little more, so anything further is sky. */
const FURTHEST = 65000;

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
    const squared = std.dot(facing.normal, facing.normal);
    if (!(squared > 1e-12)) return d.vec2f(UNWRITTEN);
    return octEncode(facing.normal * std.inverseSqrt(squared));
  },
});

/**
 * Creates ground-truth ambient occlusion (GTAO) from a depth texture drawn before shading. As
 * Jimenez and others describe it in 2016, a trace walks `slices` directions per pixel with 3 steps
 * each way and XeGTAO's falloff, and a denoise averages 3 × 3 pixels of the same surface and, by
 * default, the frames before. Sharing the occlusion with a pass dims the ambient light that
 * `shading` adds there.
 *
 * @injects hook `shading.occlusion`, which dims ambient light
 * @binds 0 storage, 1 uniform: `at` reads the active region from the state uniform
 * @binds 0 storage, 2 uniform: `at` in a pass whose camera differs from the occlusion's also binds the occlusion's camera
 * @allocates on resize: three textures for a new depth size and the bind groups of its passes; so
 * does a new depth or normal texture
 * @owns a history with two pictures, targets, 2 buffers, 2 pipelines: the denoised picture and the
 * last one, which take turns, and the raw occlusion; the settings and the state; the trace and the
 * denoise
 * @records `record` after the pass that draws `depth`, before the passes that shade. While disabled,
 * one pass clears the output.
 * @param options.camera the camera that drew `depth`, which `at` also projects through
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
  const { slices = 2, temporal = true, enabled = () => true } = options;
  if (![1, 2, 3].includes(slices)) {
    throw new RangeError(`The occlusion takes 1 to 3 slices, got ${slices}.`);
  }
  const spec = { format: 'rg16float', sampled: true } as const;
  const screen = createScreen(root, options, spec);
  const { picture, state } = screen;
  const maps = targets.create(root, screen.size, { raw: spec });
  const settings = root.createUniform(Settings, { ...defaults, ...options.settings });

  /** Returns, in y, how much around a place is the surface there, and in x how much of it is open. */
  const openIn = (seen: { readonly $: d.texture2d<d.F32> }) => (place: d.v3f) => {
    'use gpu';
    let open = d.vec2f();
    if (!screen.shows(place)) return open;
    for (const corner of tgpu.unroll(CORNERS)) {
      const near = screen.clamped(d.vec2i(std.floor(place.xy - 0.5) + corner));
      const stored = std.textureLoad(seen.$, near, 0).xy;
      const off = std.abs(stored.y - place.z) / (place.z * SAME);
      open += d.vec2f(stored.x, 1) * (overlap(place.xy, corner) * std.saturate(2 - off));
    }
    return open;
  };
  /** Returns how far from a point surfaces count, in world units. */
  const reachOf = () => {
    'use gpu';
    return std.max(settings.$.radius * REACH, 1e-6);
  };

  const openNow = openIn(picture.now);
  const openBefore = openIn(picture.before);

  const at = tgpu
    .fn(
      [d.vec3f],
      d.f32,
    )((position) => {
      'use gpu';
      const open = openNow(screen.placeOf(cameras.current.$, position));
      if (open.y < 1e-4) return 1;
      return open.x / open.y;
    })
    .pipe(options.camera.inject());

  /**
   * Returns the cosine from the eye to how high the surface at a pixel rises over the plane at
   * `here`, or `lowest`, the plane's own, where it hides nothing.
   */
  const riseAt = (near: d.v2i, here: d.v3f, up: d.v3f, toEye: d.v3f, lowest: number) => {
    'use gpu';
    const kept = screen.clamped(near);
    const there = screen.depthAt(kept);
    const rise = screen.pointAt(kept, there) - here;
    const far = std.length(rise);
    const seen = std.all(std.eq(near, kept)) && there !== cameras.farDepth();
    // Rounded to pixels, points of one plane lie a little over and under it
    if (!seen || std.dot(rise, up) <= far * 2e-3) return lowest;
    const counts = std.saturate((1 - far / reachOf()) / FALLOFF);
    return std.mix(lowest, std.dot(rise, toEye) / far, counts);
  };

  /**
   * Finds how high the surfaces around a pixel rise in a few slices through its line of sight, and
   * how much of the light from the hemisphere over its surface passes above them.
   */
  const trace = tgpu.fragmentFn({ in: { position: d.builtin.position }, out: d.vec4f })(({
    position,
  }) => {
    'use gpu';
    const pixel = d.vec2i(position.xy);
    const eye = cameras.current.$;
    const z = screen.depthAt(pixel);
    const here = screen.pointAt(pixel, z);
    const distance = std.dot(here, cameras.forwardOf(eye));
    if (z === cameras.farDepth() || distance > FURTHEST) return d.vec4f(1, 0, 0, 0);

    const toEye = cameras.towards(eye, eye.position + here);
    const up = screen.normalAt(pixel, toEye);
    const facing = std.max(std.dot(up, toEye), 1e-3);
    const side = std.normalize(std.cross(eye.up, toEye));
    const top = std.cross(toEye, side);

    // Every row and column of 3 × 3 pixels starts its slices in each third of a turn, and each
    // pixel takes all nine starts in as many frames
    const p = d.vec2u(pixel);
    const frame = temporal ? state.$.frame % FRAMES : d.u32(0);
    const start = (3 * ((p.x + p.y) % 3) + ((p.x + 2 * p.y) % 3) + 4 * frame) % 9;
    const turn = (d.f32(start) + std.fract(0.5 + d.f32(frame) * R2[0])) / 9;
    const jitter = std.fract(d.f32(start) * GOLDEN + d.f32(frame) * R2[1]);

    const clip = eye.viewProjection * d.vec4f(eye.position + here, 1);
    const scale = (d.vec2f(0.5, -0.5) * state.$.region * reachOf()) / clip.w;
    let open = d.f32(0);
    let most = d.f32(0);
    for (const slice of tgpu.unroll(std.range(slices))) {
      const angle = ((slice + turn) / slices) * Math.PI;
      const across = side * std.cos(angle) + top * std.sin(angle);
      // Where the point goes in the picture, in pixels, as it moves by the reach along the slice
      const moved = eye.viewProjection * d.vec4f(across, 0);
      const step = (moved.xy - (clip.xy / clip.w) * moved.w) * scale;
      const length = std.length(step);
      const way = step / length;

      const slant = std.dot(up, across);
      const lean = std.atan2(slant, facing);
      most += facing + slant * lean;
      for (const sign of tgpu.unroll([1, -1])) {
        // The surface's own plane hides what is under it
        const lowest = -sign * std.sin(lean);
        let horizon = d.f32(lowest);
        for (const k of tgpu.unroll(std.range(STEPS))) {
          const s = (k + std.fract(jitter + (slice + k * STEPS) * GOLDEN)) / STEPS;
          const away = d.vec2i(std.round(way * (length * s * s + CLOSEST)));
          horizon = std.max(horizon, riseAt(pixel + away * sign, here, up, toEye, lowest));
        }
        // The integral of the light between the eye and the horizon, by the cosine to the normal
        const sine = std.sqrt(std.saturate(1 - horizon * horizon));
        const arc = std.acos(std.clamp(horizon, -1, 1)) - sine * horizon;
        open += 0.5 * (facing * sine * sine + sign * slant * arc);
      }
    }
    return d.vec4f(open / most, distance, 0, 0);
  });

  const denoise = tgpu.fragmentFn({ in: { position: d.builtin.position }, out: d.vec4f })(({
    position,
  }) => {
    'use gpu';
    const pixel = d.vec2i(position.xy);
    const middle = std.textureLoad(maps.raw.$, pixel, 0).xy;
    if (middle.y === 0) return d.vec4f(1, 0, 0, 0);

    let sum = d.f32(middle.x);
    let total = d.f32(1);
    let low = d.f32(middle.x);
    let high = d.f32(middle.x);
    for (const step of tgpu.unroll(PAIRS)) {
      const a = std.textureLoad(maps.raw.$, screen.clamped(pixel + step), 0).xy;
      const b = std.textureLoad(maps.raw.$, screen.clamped(pixel - step), 0).xy;
      const opens = d.vec2f(a.x, b.x);
      // On a slope, one is as much nearer as the other is further
      const apart = std.abs(d.vec2f(a.y, b.y) - middle.y) / middle.y;
      const bend = std.abs(a.y + b.y - 2 * middle.y) / middle.y;
      const sloped = std.max(apart.x, apart.y) < STEEP;
      const off = std.select(apart, std.min(apart, d.vec2f(bend)), sloped);
      const weights = std.saturate(2 - off / BLUR_SAME);
      sum += std.dot(opens, weights);
      total += weights.x + weights.y;
      const alike = std.gt(weights, d.vec2f(0.25));
      const seen = std.select(d.vec2f(middle.x), opens, alike);
      low = std.min(low, std.min(seen.x, seen.y));
      high = std.max(high, std.max(seen.x, seen.y));
    }

    const power = settings.$.power;
    let open = std.pow(sum / total, power);
    if (temporal && state.$.settled === 1) {
      const eye = cameras.current.$;
      const world = eye.position + cameras.fromEyeAt(eye, screen.ndcOf(pixel), middle.y);
      const before = openBefore(screen.placeOf(cameras.previous.$, world));
      if (before.y > 0.05) {
        const kept = std.clamp(before.x / before.y, std.pow(low, power), std.pow(high, power));
        open = std.mix(kept, open, BLEND);
      }
    }
    return d.vec4f(std.max(open, DARKEST), middle.y, 0, 0);
  });

  const passOf = (name: string, parts: readonly bindings.Shareable[], fragment: typeof trace) =>
    screen.pass(parts, (cfg) =>
      cfg
        .createRenderPipeline({
          vertex: common.fullScreenTriangle,
          fragment,
          targets: { format: spec.format },
        })
        .$name(name),
    );
  const tracing = passOf('ao trace', screen.seen, trace);
  const denoising = passOf(
    'ao denoise',
    [maps.raw, ...(temporal ? [picture.before] : [])],
    denoise,
  );
  const into = passInto([1, 0, 0, 0]);

  const open = clearOnce([1, 0, 0, 0]);
  const inject: Inject = (cfg) => cfg.with(occlusion, at);
  const destroy = () => {
    maps.destroy();
    picture.destroy();
  };

  return {
    settings,

    get output() {
      picture.fit();
      return picture.now.output;
    },

    region: screen.region,
    part: picture.now.part,
    at,
    inject: () => inject,

    initAsync: (compile = pipelines.compile) => compile([tracing.pipeline, denoising.pipeline]),

    reset: () => picture.reset(),

    record(target, timing) {
      const encoder = encoderOf(target);
      const writes = timing?.timestampWrites;
      if (!enabled()) {
        picture.fit();
        picture.reset();
        open.clear(target, picture.now.output, picture.now.view);
        if (writes) profiler.untimedFrame(encoder, writes);
        return;
      }
      open.forget();
      maps.fit();
      screen.turn(target);
      const { opening, closing } = profiler.split(writes);
      tracing.record(encoder, into(maps.raw.view, opening));
      denoising.record(encoder, into(picture.now.view, closing));
    },

    destroy,
    [Symbol.dispose]: destroy,
  };
}
