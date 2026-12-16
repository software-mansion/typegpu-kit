import * as bindings from '../bindings.ts';
import * as cameras from '../cameras.ts';
import * as pipelines from '../pipelines.ts';
import * as targets from '../targets.ts';
import * as profiler from '../profiler.ts';
import type { Inject, Produces } from '../inject.ts';
import { memo, passInto } from '../memo.ts';
import { type SizeSource, type Depth, type DepthInput, type RenderedInput } from '../targets.ts';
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
import { dtOf, encoderOf, type Frame } from '../frames.ts';
import {
  fitRegion,
  within,
  type FloatTexture,
  type Rendered,
  sourceOf,
  sharedOf,
  type Pixel,
} from './post.ts';

/** WebGPU guarantees render, filter and blend support for this format. */
const FORMAT = 'rgba16float';
/** Pixels on each side of a tile, whose largest radius scales the gather around it. */
const TILE = 16;
const HALF_TILE = TILE / 2;

export const Settings = /* @__PURE__ */ d.struct({
  /** Sets the distance in focus, in world units along the view direction. */
  focus: d.f32,
  /**
   * Sets the diameter of the lens opening, in world units. A 50 mm lens at f/2 in a scene in
   * metres opens 0.025.
   */
  aperture: d.f32,
  /** Sets the largest blur radius, as a fraction of the picture height. */
  limit: d.f32,
});

export const defaults: d.Infer<typeof Settings> = {
  focus: 10,
  aperture: 0.05,
  limit: 0.02,
};

/** Returns the signed blur radius, as a fraction of the picture height, at an eye distance. */
export type Radius = (distance: number, uv: d.v2f) => number;

interface LensBase {
  /** Linear picture to blur. */
  readonly source: Rendered;
  /** Sets the rings of taps, 3 for 49 taps or 2 for 25. Default 3. */
  readonly rings?: 2 | 3;
  /** Supplies the distance and radius callbacks. Default none. */
  readonly shared?: readonly bindings.Shareable[] | bindings.Shared;
  /** Overrides the active source region. Default the source region. */
  readonly region?: SizeSource;
  /** Sets the initial focus, aperture and radius limit. Default `defaults`. */
  readonly settings?: Partial<d.InferInput<typeof Settings>>;
}

export type Lens = LensBase &
  (
    | {
        readonly camera: cameras.View;
        readonly depth: Produces<Depth> & { readonly region?: SizeSource };
        readonly radius?: Radius;
        /** Enables `aim` and sets its pull per second. Default false. */
        readonly autofocus?: boolean | { readonly pull?: number };
        readonly distanceAt?: never;
      }
    | {
        /** Returns positive eye distance at top-left UV in the active picture. */
        readonly distanceAt: (uv: d.v2f) => number;
        readonly radius: Radius;
        readonly camera?: never;
        readonly depth?: never;
        readonly autofocus?: never;
      }
  );

export interface Gather extends Disposable {
  readonly settings: TgpuUniform<typeof Settings>;
  /** Share with the pass that runs `composite`, along with any custom reader parts. */
  readonly part: bindings.AnyPart;
  /** Combines the sharp source with the gathered blur, preserving source alpha. */
  readonly composite: Pixel;
  /** Fills `dof.circle` in a pipeline that shares this lens. */
  inject(): Inject;
  /** With autofocus, sets a point to follow in top-left picture UV. */
  aim?(x: number, y: number): void;
  initAsync(compile?: pipelines.Compile): Promise<void>;
  record(target: Frame | TgpuCommandEncoder, options?: RecordOptions): void;
  destroy(): void;
}

export interface Dof extends Gather, Rendered {
  readonly output: FloatTexture;
  readonly region: SizeSource;
}

interface Autofocus {
  aim(x: number, y: number): void;
}

export interface RecordOptions extends profiler.Timed {
  /** Sets the seconds the focus moves by. Default the frame's `dt`, or all the way. */
  readonly dt?: number;
}

/** Where `aim` asked to focus, and the focus that follows it. */
const Focus = /* @__PURE__ */ d.struct({
  /** The point `aim` asked for, from 0 to 1 over the picture. */
  aim: d.vec2f,
  /** 1 while an `aim` waits for the kernel to read the distance there. */
  asked: d.u32,
  /** 1 once the kernel has read an aimed distance, so the focus moves towards it. */
  aimed: d.u32,
  /** The distance the focus moves towards, and the distance in focus now. */
  goal: d.f32,
  focus: d.f32,
});
const FOCUS_OFFSET = /* @__PURE__ */ d.memoryLayoutOf(Focus, (focus) => focus.focus).offset;
const SETTINGS_FOCUS = /* @__PURE__ */ d.memoryLayoutOf(
  Settings,
  (settings) => settings.focus,
).offset;

/** Sizes in texels: the source region, its half, its tiles, and the depth's share. */
const Regions = /* @__PURE__ */ d.struct({
  source: d.vec2f,
  half: d.vec2f,
  tiles: d.vec2f,
  depth: d.vec2f,
});

/**
 * Steps through the gather's rings: ring `r` of `rings` holds `8r` taps, odd rings turned half a
 * step. A quarter turn maps a ring onto itself, so each step reads four taps a quarter turn apart
 * and turns its direction by one tap. Gives each ring's steps, share of the reach, start direction
 * and one tap's turn as cosine and sine.
 */
const ringSteps = (rings: number) =>
  Array.from({ length: rings }, (_ring, r) => {
    const ring = r + 1;
    const turn = (2 * Math.PI) / (ring * 8);
    const start = (ring % 2) * 0.5 * turn;
    return [
      ring * 2,
      ring / rings,
      Math.cos(start),
      Math.sin(start),
      Math.cos(turn),
      Math.sin(turn),
    ] as const;
  });

const prepareLayout = /* @__PURE__ */ tgpu.bindGroupLayout({
  source: { texture: d.texture2d(d.f32) },
});
const depthLayout = /* @__PURE__ */ tgpu.bindGroupLayout({
  depth: { texture: d.textureDepth2d() },
});
const tilesLayout = /* @__PURE__ */ tgpu.bindGroupLayout({
  prepared: { texture: d.texture2d(d.f32) },
});
const reachLayout = /* @__PURE__ */ tgpu.bindGroupLayout({
  tiles: { texture: d.texture2d(d.f32) },
});
const gatherLayout = /* @__PURE__ */ tgpu.bindGroupLayout({
  prepared: { texture: d.texture2d(d.f32) },
  reach: { texture: d.texture2d(d.f32) },
});
const pictures = {
  prepared: { texture: d.texture2d(d.f32) },
  blurred: { texture: d.texture2d(d.f32) },
};
const shown = /* @__PURE__ */ bindings.layout(pictures);
const withDepth = /* @__PURE__ */ bindings.layout({
  ...pictures,
  depth: { texture: d.textureDepth2d() },
});
const depthOf = /* @__PURE__ */ tgpu.accessor(d.textureDepth2d(), () => depthLayout.$.depth);
const customDistance = /* @__PURE__ */ tgpu.slot<((uv: d.v2f) => number) | null>(null);
const missingCircle = /* @__PURE__ */ tgpu.comptime((): never => {
  throw new Error('Share the lens (`shared: [lens]`) before reading `dof.circle`.');
});
const circleOf = /* @__PURE__ */ tgpu.slot<(uv: d.v2f) => number>((_uv) => {
  'use gpu';
  return missingCircle();
});

const outside = (): never => {
  throw new Error(
    'Call `dof.thinLens`, `dof.distanceAt` and `dof.focus` only from the `radius` callback of `dof.create`.',
  );
};
const settingsOf = /* @__PURE__ */ tgpu.accessor(Settings, outside);
const regionsOf = /* @__PURE__ */ tgpu.accessor(Regions, outside);
const radiusOf = /* @__PURE__ */ tgpu.slot<Radius>();

const depthAt = (uv: d.v2f) => {
  'use gpu';
  const region = regionsOf.$.depth;
  const texel = std.clamp(d.vec2i(uv * region), d.vec2i(), d.vec2i(region) - 1);
  return std.textureLoad(depthOf.$, texel, 0);
};

/**
 * Returns the distance along the view direction to what the depth holds at a point of the
 * picture, from 0 to 1 over its region. Call it only from the `radius` callback, such as
 * `dof.thinLens(distance, dof.distanceAt(cursor.$))` to focus under a pointer.
 */
export const distanceAt = (uv: d.v2f) => {
  'use gpu';
  if (customDistance.$ !== null) return customDistance.$(uv);
  return cameras.distanceOf(cameras.current.$, depthAt(uv));
};

/**
 * Returns the thin-lens blur radius at an eye distance with `focus` in focus and the settings'
 * aperture, as a fraction of the picture height. It is negative in front of the focus. It reads
 * the settings, so call it only from the `radius` callback.
 */
export const thinLens = (distance: number, focus: number) => {
  'use gpu';
  // The focal length over the sensor height
  const focal = cameras.lensOf(cameras.current.$).y / 2;
  return 0.5 * settingsOf.$.aperture * focal * (1 / focus - 1 / distance);
};

/**
 * Returns the distance in focus, `settings.focus`, which follows `aim`. Call it only from the
 * `radius` callback.
 */
export const focus = () => {
  'use gpu';
  return settingsOf.$.focus;
};

const atFocus = (distance: number, _uv: d.v2f) => {
  'use gpu';
  return thinLens(distance, focus());
};

/**
 * Returns the signed blur radius `record` last prepared at a point of the picture, from 0 to 1
 * over its region, as a fraction of the picture height. Call it from a pipeline piped with
 * `blur.inject()`, such as a final pass's `grade` showing the focus.
 */
export const circle = (uv: d.v2f) => {
  'use gpu';
  return circleOf.$(uv);
};

const radiusAt = (distance: number, uv: d.v2f) => {
  'use gpu';
  const limit = settingsOf.$.limit;
  return std.clamp(radiusOf.$(distance, uv), -limit, limit);
};

/** Averages 2 × 2 pixels and stores the radius at the nearest of their depths in alpha. */
const prepare = /* @__PURE__ */ tgpu.fragmentFn({
  in: { position: d.builtin.position },
  out: d.vec4f,
})(({ position }) => {
  'use gpu';
  const region = regionsOf.$.source;
  const corner = d.vec2i(position.xy) * 2;
  const last = d.vec2i(region) - 1;
  let color = d.vec3f();
  let z = d.f32(customDistance.$ === null ? cameras.farDepth() : 3.4e38);
  for (const y of tgpu.unroll([0, 1])) {
    for (const x of tgpu.unroll([0, 1])) {
      const texel = std.min(corner + d.vec2i(x, y), last);
      color += std.textureLoad(prepareLayout.$.source, texel, 0).xyz;
      const uv = (d.vec2f(texel) + 0.5) / region;
      if (customDistance.$ === null) z = cameras.nearerDepth()(z, depthAt(uv));
      else z = std.min(z, customDistance.$(uv));
    }
  }

  const uv = (d.vec2f(corner) + 1) / region;
  const distance = customDistance.$ === null ? cameras.distanceOf(cameras.current.$, z) : z;
  return d.vec4f(color * 0.25, radiusAt(distance, uv));
});

/** Takes the largest radius in the half-resolution texels of a tile. */
const tile = /* @__PURE__ */ tgpu.fragmentFn({
  in: { position: d.builtin.position },
  out: d.vec4f,
})(({ position }) => {
  'use gpu';
  const first = d.vec2i(position.xy) * HALF_TILE;
  const last = d.vec2i(regionsOf.$.half) - 1;
  let most = d.f32(0);
  for (const y of std.range(HALF_TILE)) {
    for (const x of std.range(HALF_TILE)) {
      const texel = std.min(first + d.vec2i(d.i32(x), d.i32(y)), last);
      most = std.max(most, std.abs(std.textureLoad(tilesLayout.$.prepared, texel, 0).w));
    }
  }
  return d.vec4f(most, 0, 0, 0);
});

/** Takes the largest radius in the tiles that the largest circle `limit` allows can reach. */
const reachTile = /* @__PURE__ */ tgpu.fragmentFn({
  in: { position: d.builtin.position },
  out: d.vec4f,
})(({ position }) => {
  'use gpu';
  const tileAt = d.vec2i(position.xy);
  const lastTile = d.vec2i(regionsOf.$.tiles) - 1;
  const tiles = d.i32(std.max(std.ceil((settingsOf.$.limit * regionsOf.$.half.y) / HALF_TILE), 1));
  const first = std.max(tileAt - tiles, d.vec2i());
  const last = std.min(tileAt + tiles, lastTile);
  let most = d.f32(0);
  for (let y = first.y; y <= last.y; y++) {
    for (let x = first.x; x <= last.x; x++) {
      most = std.max(most, std.textureLoad(reachLayout.$.tiles, d.vec2i(x, y), 0).x);
    }
  }
  return d.vec4f(most, 0, 0, 0);
});

/** @hidden */
type CheckedLens<S, D> = Omit<LensBase, 'source'> & { readonly source: S & RenderedInput<S> } & (
    | {
        readonly camera: cameras.View;
        readonly depth: D & DepthInput<D>;
        readonly radius?: Radius;
        /** Enables `aim` and sets its pull per second. Default false. */
        readonly autofocus?: boolean | { readonly pull?: number };
        readonly distanceAt?: never;
      }
    | {
        /** Returns positive eye distance at top-left UV in the active picture. */
        readonly distanceAt: (uv: d.v2f) => number;
        readonly radius: Radius;
        readonly camera?: never;
        readonly depth?: never;
        readonly autofocus?: never;
      }
  );

/**
 * Creates depth of field. A prepare pass halves the source and stores a signed blur radius from
 * `radius`. A tiles pass finds the largest radius in each 16 × 16 pixels, and a reach pass the
 * largest that can spread onto each tile. A gather pass scales rings of taps to that radius, keeps
 * the far field from bleeding onto what is sharper and spreads the near field over it, as Jimenez
 * describes it in 2014. A composite pass mixes the blur into the full-size source by the radius at
 * each pixel.
 *
 * @injects hook the circle of confusion reader for `dof.circle`
 * @binds 0 storage, 1 uniform: `dof.circle` reads the active regions
 * @binds 0 storage, 2 uniform: `composite` reads settings and regions, plus the camera or custom readers
 * @binds 1 storage, 2 uniform: autofocus reads the focus state, settings and regions, plus the camera
 * @binds 1 uniform: elapsed time for autofocus with a finite `pull`
 * @allocates on first use and resize: targets and bind groups. New inputs also need bind groups.
 * @owns targets, 2 or 4 buffers, a sampler, 4 to 6 pipelines, bind groups, bindings with a
 * separate composite, a shared group from `post` with parts: four preparation targets and pipelines,
 * settings and regions. `create` adds a composite target and pipeline. Autofocus adds two
 * buffers and a compute pipeline.
 * @records When enabled, autofocus dispatches once and copies the focus before the four
 * preparation passes. Only `create` records a separate composite.
 * @returns depth of field you record every frame and destroy
 */
export function create<S, D = Produces<Depth>>(
  root: TgpuRoot,
  options: CheckedLens<S, D> & { autofocus: true | object },
): Dof & Autofocus;
export function create<S, D = Produces<Depth>>(root: TgpuRoot, options: CheckedLens<S, D>): Dof;
export function create(root: TgpuRoot, options: Lens): Dof {
  return build(root, options, true);
}

/**
 * Prepares four passes for `finish.create` with `shared: [lens]` and `beforeTone: lens.composite`.
 *
 * @returns a lens you record before the final pass and destroy after use
 */
export function gather<S, D = Produces<Depth>>(
  root: TgpuRoot,
  options: CheckedLens<S, D> & { autofocus: true | object },
): Gather & Autofocus;
export function gather<S, D = Produces<Depth>>(root: TgpuRoot, options: CheckedLens<S, D>): Gather;
export function gather(root: TgpuRoot, options: Lens): Gather {
  return build(root, options, false);
}

function build(root: TgpuRoot, options: Lens, materialize: true): Dof;
function build(root: TgpuRoot, options: Lens, materialize: false): Gather;
function build(root: TgpuRoot, options: Lens, materialize: boolean): Gather {
  const { depth, camera: view, rings = 3, autofocus } = options;
  const pull = typeof autofocus === 'object' ? (autofocus.pull ?? Infinity) : Infinity;
  const source = sourceOf(options);
  const shared = sharedOf(root, options.shared);
  if (rings !== 2 && rings !== 3) {
    throw new RangeError(`Depth of field takes 2 or 3 rings, got ${rings}.`);
  }
  if (!(pull > 0)) {
    throw new RangeError(`Depth of field takes a pull above 0 per second, got ${pull}.`);
  }

  // The source texture as `record` or `output` last took it, which the targets follow
  let current: FloatTexture | undefined;
  const full: SizeSource = {
    get width() {
      return current!.props.size[0];
    },
    get height() {
      return current!.props.size[1] ?? 1;
    },
  };

  const chain = targets.create(root, full, {
    prepared: { format: FORMAT, scale: 0.5, sampled: true },
    tiles: { format: 'r16float', scale: 1 / TILE, sampled: true },
    reach: { format: 'r16float', scale: 1 / TILE, sampled: true },
    blurred: { format: FORMAT, scale: 0.5, sampled: true },
  });
  const result = materialize ? targets.create(root, full, { picture: targets.HDR }) : undefined;
  const settings = root.createUniform(Settings, { ...defaults, ...options.settings });
  const regions = root.createUniform(Regions);
  const sampler = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const textures = { prepared: chain.prepared, blurred: chain.blurred };
  const sampled = memo((deep: Depth) => deep.createView(d.textureDepth2d()));
  let deep: Depth | undefined;
  const cameraPart = depth
    ? withDepth.bind({
        ...textures,
        depth: {
          get output() {
            return sampled(deep!);
          },
        },
      })
    : undefined;
  const part = cameraPart ?? shown.bind(textures);
  const readCircle = (uv: d.v2f) => {
    'use gpu';
    const half = regions.$.half;
    const texel = std.clamp(d.vec2i(uv * half), d.vec2i(), d.vec2i(half) - 1);
    return std.textureLoad(part.$.prepared, texel, 0).w;
  };
  const fill: Inject = (cfg) =>
    (view ? cfg.pipe(view.inject()) : cfg)
      .with(settingsOf, settings)
      .with(regionsOf, regions)
      .with(customDistance, options.distanceAt ?? null)
      .with(radiusOf, options.radius ?? atFocus);
  const composite = tgpu
    .fn((sharp: d.v4f, uv: d.v2f) => {
      'use gpu';
      const radius = radiusAt(distanceAt(uv), uv);

      const size = d.vec2f(std.textureDimensions(part.$.blurred));
      const at = within((uv * regions.$.half) / size, regions.$.half, size);
      const blurred = std.textureSampleLevel(part.$.blurred, sampler.$, at, 0);
      const half = std.textureSampleLevel(part.$.prepared, sampler.$, at, 0).xyz;
      // Below a pixel the source is sharp, and from 3 pixels the half-resolution blur is
      const pixels = std.abs(radius) * regions.$.source.y;
      const sharpness = (1 - std.saturate((pixels - 1) / 2)) * (1 - blurred.w);
      const color = blurred.xyz + (sharp.xyz - half) * sharpness;
      return d.vec4f(std.max(color, d.vec3f()), sharp.w);
    })
    .pipe(fill)
    .pipe((cfg) => (cameraPart ? cfg.with(depthOf, () => cameraPart.$.depth) : cfg));
  const steps = ringSteps(rings);
  // The centre and 8r taps on each ring r
  const taps = 1 + 4 * rings * (rings + 1);

  /** Gathers rings of taps around each half-resolution texel, near and far fields apart. */
  const gatherRings = tgpu.fragmentFn({
    in: { position: d.builtin.position },
    out: d.vec4f,
  })(({ position }) => {
    'use gpu';
    const regionsNow = regionsOf.$;
    const pixel = d.vec2i(position.xy);
    const last = d.vec2i(regionsNow.half) - 1;
    const center = std.textureLoad(gatherLayout.$.prepared, pixel, 0);

    // Radii in half-resolution texels
    const scale = regionsNow.half.y;

    const tileAt = d.vec2i(std.floor(position.xy / HALF_TILE));
    const spread = std.textureLoad(gatherLayout.$.reach, tileAt, 0).x * scale;
    if (spread < 0.5) return d.vec4f(center.xyz, 0);

    const self = std.abs(center.w) * scale;
    const selfWeight = 1 / (Math.PI * std.max(self, 0.5) * std.max(self, 0.5));
    let far = d.vec4f();
    let near = d.vec4f();
    if (center.w < 0) near = d.vec4f(center.xyz, 1) * selfWeight;
    else far = d.vec4f(center.xyz, 1) * selfWeight;

    for (const step of tgpu.unroll(steps)) {
      const reach = step[1] * spread;
      let direction = d.vec2f(step[2], step[3]);
      for (let j = d.u32(0); j < step[0]; j++) {
        const quarters = [
          d.vec2f(direction),
          d.vec2f(-direction.y, direction.x),
          std.neg(direction),
          d.vec2f(direction.y, -direction.x),
        ];
        for (const quarter of tgpu.unroll([0, 1, 2, 3])) {
          const offset = quarters[quarter] * reach;
          const at = std.clamp(d.vec2i(std.floor(position.xy + offset)), d.vec2i(), last);
          const tap = std.textureLoad(gatherLayout.$.prepared, at, 0);
          const radius = std.abs(tap.w) * scale;
          // A far tap counts where the smaller of its circle and the centre's reaches the centre,
          // so a sharper centre keeps its edge. A near tap counts where its own circle reaches
          const spot = std.select(std.min(radius, self), radius, tap.w < 0);
          const cover = std.saturate(spot - reach + 0.5);
          const weight = cover / (Math.PI * std.max(spot, 0.5) * std.max(spot, 0.5));
          const sample = d.vec4f(tap.xyz, 1) * weight;
          if (tap.w < 0) near += sample;
          else far += sample;
        }
        direction = d.vec2f(
          step[4] * direction.x - step[5] * direction.y,
          step[5] * direction.x + step[4] * direction.y,
        );
      }
    }

    // Each tap stands for an equal share of the disc, which the near field covers this much of
    const alpha = std.saturate((near.w * Math.PI * spread * spread) / taps);
    const front = near.xyz / std.max(near.w, 1e-6);
    const back = std.select(far.xyz / std.max(far.w, 1e-6), front, far.w <= 0);
    return d.vec4f(std.mix(back, front, alpha), alpha);
  });

  const configured = shared ? root.pipe(fill).pipe(shared.inject()) : root.pipe(fill);
  const pipeline = (fragment: typeof prepare, format: 'rgba16float' | 'r16float' = FORMAT) =>
    configured.createRenderPipeline({
      vertex: common.fullScreenTriangle,
      fragment,
      targets: { format },
    });
  const preparing = pipeline(prepare);
  const tiling = pipeline(tile, 'r16float');
  const reaching = pipeline(reachTile, 'r16float');
  const gathering = pipeline(gatherRings);
  const lens = result ? bindings.share(root, [part]) : undefined;
  const compositing = lens
    ? configured.pipe(lens.inject()).createRenderPipeline({
        vertex: common.fullScreenTriangle,
        fragment: tgpu.fragmentFn({ in: { position: d.builtin.position }, out: d.vec4f })(
          ({ position }) => {
            'use gpu';
            const sharp = std.textureLoad(prepareLayout.$.source, d.vec2i(position.xy), 0);
            return composite(sharp, position.xy / regions.$.source);
          },
        ),
        targets: { format: FORMAT },
      })
    : undefined;

  const depthGroup = memo((texture: Depth) =>
    root.createBindGroup(depthLayout, { depth: sampled(texture) }),
  );
  const sourceGroup = memo((picture: FloatTexture) =>
    root.createBindGroup(prepareLayout, { source: picture }),
  );
  const prepared = memo((picture: FloatTexture, texture: Depth | undefined) => {
    const held = preparing.with(sourceGroup(picture));
    return texture ? held.with(depthGroup(texture)) : held;
  });
  const focusControl = () => {
    const state = root.createBuffer(Focus).$usage('storage');
    const focusing = state.as('mutable');
    const pace = root.createUniform(d.f32);
    /** Reads the distance under an asked aim, then moves the focus towards it, evenly in blur. */
    const move = tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      if (focusing.$.asked === 1) {
        focusing.$.goal = distanceAt(focusing.$.aim);
        focusing.$.asked = 0;
        focusing.$.aimed = 1;
      }
      const now = settingsOf.$.focus;
      if (focusing.$.aimed === 0) {
        focusing.$.focus = now;
        return;
      }
      let share = d.f32(1);
      if (pull < Infinity) share = 1 - std.exp(-pace.$ * pull);
      focusing.$.focus = 1 / std.mix(1 / now, 1 / focusing.$.goal, share);
    });

    const moving = configured.createComputePipeline({ compute: move });
    const moved = memo((texture: Depth) => moving.with(depthGroup(texture)));
    return { state, pace, moving, moved };
  };
  const control = autofocus ? focusControl() : undefined;
  const tiled = memo((half: TgpuTexture & SampledFlag) =>
    tiling.with(root.createBindGroup(tilesLayout, { prepared: half })),
  );
  const reached = memo((tiles: TgpuTexture & SampledFlag) =>
    reaching.with(root.createBindGroup(reachLayout, { tiles })),
  );
  const gathered = memo((half: TgpuTexture & SampledFlag, reach: TgpuTexture & SampledFlag) =>
    gathering.with(root.createBindGroup(gatherLayout, { prepared: half, reach })),
  );
  const into = passInto();

  const sizes = {
    source: [0, 0] as [number, number],
    half: [0, 0] as [number, number],
    tiles: [0, 0] as [number, number],
    depth: [0, 0] as [number, number],
  };
  const measure = () => {
    const changed = fitRegion(sizes.source, current!, source.region);
    const [width, height] = sizes.source;
    const depthRegion = depth?.region;
    const depthWidth = deep
      ? Math.max(
          1,
          Math.min(
            deep.props.size[0],
            depthRegion?.width ?? Math.ceil((deep.props.size[0] * width) / full.width),
          ),
        )
      : 0;
    const depthHeight = deep
      ? Math.max(
          1,
          Math.min(
            deep.props.size[1] ?? 1,
            depthRegion?.height ?? Math.ceil(((deep.props.size[1] ?? 1) * height) / full.height),
          ),
        )
      : 0;
    if (!changed && sizes.depth[0] === depthWidth && sizes.depth[1] === depthHeight) return;

    sizes.half = [Math.ceil(width / 2), Math.ceil(height / 2)];
    sizes.tiles = [Math.ceil(width / TILE), Math.ceil(height / TILE)];
    sizes.depth = [depthWidth, depthHeight];
    regions.write(sizes);
  };

  const follow = () => {
    current = source.output;
    chain.fit();
    result?.fit();
  };

  const destroy = () => {
    chain.destroy();
    result?.destroy();
    control?.state.destroy();
  };
  const warm: pipelines.Warmable[] = [preparing, tiling, reaching, gathering];
  if (compositing) warm.push(compositing);
  if (control) warm.push(control.moving);

  const blur: Gather = {
    settings,
    part,
    composite,
    inject: () => (cfg) => cfg.with(circleOf, readCircle),
    initAsync: (compile = pipelines.compile) => compile(warm),
    ...(control && {
      aim(x: number, y: number) {
        control.state.patch({ aim: d.vec2f(x, y), asked: 1 });
      },
    }),

    record(target, recording) {
      follow();
      const encoder = encoderOf(target);
      deep = depth?.output;
      measure();
      const { opening, closing } = profiler.split(recording?.timestampWrites);
      const group = shared?.group();

      if (control && deep) {
        const { state, pace, moved } = control;
        pace.write(dtOf(target, recording?.dt));
        const movePass = encoder.beginComputePass();
        movePass.setPipeline(moved(deep));
        movePass.dispatchWorkgroups(1);
        movePass.end();
        // Copy the focus into the settings through the encoder, so the passes below read it
        root
          .unwrap(encoder)
          .copyBufferToBuffer(
            root.unwrap(state),
            FOCUS_OFFSET,
            root.unwrap(settings.buffer),
            SETTINGS_FOCUS,
            d.sizeOf(d.f32),
          );
      }

      const preparePass = encoder.beginRenderPass(into(chain.prepared.view, opening));
      preparePass.setViewport(0, 0, sizes.half[0], sizes.half[1], 0, 1);
      if (shared && group) preparePass.setBindGroup(shared.layout, group);
      preparePass.setPipeline(prepared(current!, deep));
      preparePass.draw(3);
      preparePass.end();

      const tilesPass = encoder.beginRenderPass(into(chain.tiles.view));
      tilesPass.setViewport(0, 0, sizes.tiles[0], sizes.tiles[1], 0, 1);
      tilesPass.setPipeline(tiled(chain.prepared.output));
      tilesPass.draw(3);
      tilesPass.end();

      const reachPass = encoder.beginRenderPass(into(chain.reach.view));
      reachPass.setViewport(0, 0, sizes.tiles[0], sizes.tiles[1], 0, 1);
      reachPass.setPipeline(reached(chain.tiles.output));
      reachPass.draw(3);
      reachPass.end();

      const gatherPass = encoder.beginRenderPass(
        into(chain.blurred.view, result ? undefined : closing),
      );
      gatherPass.setViewport(0, 0, sizes.half[0], sizes.half[1], 0, 1);
      gatherPass.setPipeline(gathered(chain.prepared.output, chain.reach.output));
      gatherPass.draw(3);
      gatherPass.end();

      if (!result || !compositing || !lens) return;
      const compositePass = encoder.beginRenderPass(into(result.picture.view, closing));
      compositePass.setViewport(0, 0, sizes.source[0], sizes.source[1], 0, 1);
      if (shared && group) compositePass.setBindGroup(shared.layout, group);
      lens.bind(compositePass);
      compositePass.setBindGroup(prepareLayout, sourceGroup(current!));
      compositePass.setPipeline(compositing);
      compositePass.draw(3);
      compositePass.end();
    },

    destroy,
    [Symbol.dispose]: destroy,
  };
  if (!result) return blur;
  const fullBlur: Dof = {
    ...blur,
    get output() {
      follow();
      return result.picture.output;
    },
    region: {
      get width() {
        return sizes.source[0];
      },
      get height() {
        return sizes.source[1];
      },
    },
  };
  return fullBlur;
}
