import {
  d,
  std,
  type StorageFlag,
  type TgpuBuffer,
  type TgpuComputePass,
  type TgpuComputePipeline,
  type TgpuUniform,
} from 'typegpu';
import type * as cameras from '../../cameras.ts';
import type { Frame } from '../../frames.ts';
import type * as images from '../../images.ts';
import * as passes from '../../passes.ts';
import type * as pipelines from '../../pipelines.ts';
import type { Tone } from '../../post/tone.ts';
import type { List, Live } from '../../table.ts';
import type { Point } from '../shading.ts';

/** Axis-aligned bounding box of a splat cloud in its local coordinates. */
export interface Bounds {
  readonly min: readonly [number, number, number];
  readonly max: readonly [number, number, number];
}

/** Supported spherical harmonics degree (`0` = view-independent DC only, up to `3`). */
export type Degree = 0 | 1 | 2 | 3;

/**
 * Unpacked 3D Gaussian splat record — the public seam for `edit`, `shade`, `from` and `gpu.splat`.
 * Copy an existing splat with `Splat(s)` before modifying fields.
 */
export const Splat = /* @__PURE__ */ d.struct({
  /** Centre of the Gaussian in cloud space. */
  position: d.vec3f,
  /**
   * Peak opacity (`>= 0`). Zero or negative culls the splat. Values above `1` widen a solid
   * plateau core (up to `1.5625`, as emitted by SOG v3 decimated LODs).
   */
  opacity: d.f32,
  /** Standard deviations along the Gaussian's three local axes. */
  scale: d.vec3f,
  /** Unit orientation quaternion `[x, y, z, w]`. */
  rotation: d.vec4f,
  /** Base or view-evaluated RGB colour. */
  color: d.vec3f,
});

export type Splat = d.InferGPU<typeof Splat>;

/**
 * Packed 40-byte GPU splat layout shared by CPU captures, SOG v2/v3 decodes and streamed LOD
 * pools. All fields are scalars so alignment stays 4 bytes with zero padding.
 *
 * @internal
 */
export const PackedSplat = /* @__PURE__ */ d.struct({
  x: d.f32,
  y: d.f32,
  z: d.f32,
  sx: d.f32,
  sy: d.f32,
  sz: d.f32,
  rotXY: d.u32,
  rotZW: d.u32,
  colorRG: d.u32,
  colorBA: d.u32,
});

export type PackedSplat = d.InferGPU<typeof PackedSplat>;

/** Per-cloud transform and display settings written via `settings.patch`. */
export const Settings = /* @__PURE__ */ d.struct({
  /** World-space translation of the cloud origin. */
  position: d.vec3f,
  /** Uniform scale applied to positions and standard deviations. */
  size: d.f32,
  /** Unit quaternion `[x, y, z, w]` rotating the cloud and its SH directions. */
  rotation: d.vec4f,
  /** Multiplier applied to every splat's opacity. */
  opacity: d.f32,
  /** Multiplier applied to evaluated colour after decoding. */
  intensity: d.f32,
  /** Opacity threshold for depth-only passes such as shadow maps. */
  solid: d.f32,
  /** Multiplier applied only to splat radii, for ellipsoid inspection. */
  splatScale: d.f32,
});

export type Settings = d.InferGPU<typeof Settings>;

/** Default cloud settings: identity transform, full opacity, intensity 1, solid cutout 0.35. */
export const defaults: d.Infer<typeof Settings> = /* @__PURE__ */ Object.freeze({
  position: d.vec3f(0, 0, 0),
  size: 1,
  rotation: d.vec4f(0, 0, 0, 1),
  opacity: 1,
  intensity: 1,
  solid: 0.35,
  splatScale: 1,
});

/** Per-chunk LOD state passed to `stream`'s `edit(splat, chunk)` hook. */
export const Chunk = /* @__PURE__ */ d.struct({
  /** LOD level of this splat's chunk (`0` is the finest). */
  level: d.u32,
  /** Arrival fade in `(0, 1]` as a newly streamed refinement eases in. */
  shown: d.f32,
});

export type Chunk = d.InferGPU<typeof Chunk>;

/** Vertex record emitted by a splat drawing. */
export const Corner = /* @__PURE__ */ d.struct({
  position: d.vec4f,
  gauss: d.vec2f,
  color: d.vec4f,
  world: d.vec3f,
  core: d.f32,
});

export type Corner = d.InferGPU<typeof Corner>;

/** Pixel data produced by a splat drawing for pass outputs such as `reactive`. */
export const Seen = /* @__PURE__ */ d.struct({
  world: d.vec3f,
  color: d.vec4f,
});

export type Seen = d.InferGPU<typeof Seen>;

/**
 * Pass output writing a splat's coverage as a TAA reactive mask (`r` channel) so animated or
 * edited splat clouds avoid temporal ghosting.
 */
export const reactive: passes.Output<{ readonly color: d.v4f }, unknown, 'float'> =
  /* @__PURE__ */ passes.output(d.vec4f, {
    write: (pixel: { readonly color: d.v4f }) => {
      'use gpu';
      return d.vec4f(pixel.color.w, 0, 0, 1);
    },
  });

/**
 * Returns the shortest local axis of `splat` as a unit world/cloud-space normal. Its sign follows
 * the rotation alone; the `point.normal` that `shade` receives is this axis turned toward the
 * camera.
 */
export const normalOf = (splat: Splat): d.v3f => {
  'use gpu';
  const q = std.normalize(splat.rotation);
  const s = splat.scale;
  let local = d.vec3f(0, 0, 1);
  if (s.x <= s.y && s.x <= s.z) {
    local = d.vec3f(1, 0, 0);
  } else if (s.y <= s.z) {
    local = d.vec3f(0, 1, 0);
  }
  const t = std.cross(q.xyz, local) * 2;
  return std.normalize(local + t * q.w + std.cross(q.xyz, t));
};

/** Columnar CPU arrays passed to `splats.data(columns)`. */
export interface Columns {
  /** Tightly packed `[x, y, z]` centres, length `3 * count`. */
  readonly positions: Float32Array;
  /** Tightly packed `[sx, sy, sz]` positive standard deviations, length `3 * count`. */
  readonly scales: Float32Array;
  /** Tightly packed `[x, y, z, w]` unit quaternions, length `4 * count`. */
  readonly rotations: Float32Array;
  /** Tightly packed `[r, g, b]` base colours, length `3 * count`. */
  readonly colors: Float32Array;
  /** Per-splat peak opacities (`>= 0`), length `count`. */
  readonly opacities: Float32Array;
  /**
   * Optional interleaved higher-order spherical harmonics (`[c0.r, c0.g, c0.b, c1.r, ...]`),
   * length `count * coeffs * 3` where `coeffs` is 3 (degree 1), 8 (degree 2) or 15 (degree 3).
   */
  readonly sh?: Float32Array;
  /** Whether the source was trained with Mip-Splatting / EWA antialiasing. Default `false`. */
  readonly antialiased?: boolean;
}

/** PlayCanvas SOG v2 or v3 `meta.json` descriptor. */
export interface SogMeta {
  readonly version: number;
  readonly count: number;
  readonly model?: string;
  readonly means: {
    readonly mins: readonly number[];
    readonly maxs: readonly number[];
    readonly files?: readonly string[];
  };
  readonly scales: {
    readonly codebook: readonly number[];
    readonly files?: readonly string[];
  };
  readonly quats?: {
    readonly files?: readonly string[];
  };
  readonly sh0: {
    readonly codebook: readonly number[];
    readonly files?: readonly string[];
  };
  readonly shN?: {
    readonly count: number;
    /** Spherical harmonics bands stored in the palette (`1`–`4`). */
    readonly bands: number;
    readonly codebook: readonly number[];
    readonly files?: readonly string[];
  };
}

/** Decoded SOG v2/v3 texture planes passed to `readSog`. */
export interface SogPictures {
  readonly meansL: images.Picture;
  readonly meansU: images.Picture;
  readonly quats: images.Picture;
  readonly scales: images.Picture;
  readonly sh0: images.Picture;
  readonly shN?: {
    readonly labels: images.Picture;
    readonly centroids: images.Picture;
  };
}

/** PlayCanvas streamed SOG (`lod-meta.json`) leaf level entry. */
export interface LodRange {
  readonly file: number;
  readonly offset: number;
  readonly count: number;
}

/** Spatial tree node in a PlayCanvas `lod-meta.json` manifest. */
export interface LodNode {
  readonly bound: {
    readonly min: readonly number[];
    readonly max: readonly number[];
  };
  readonly children?: readonly LodNode[];
  readonly lods?: Readonly<Record<string, LodRange | undefined>>;
}

/** PlayCanvas streamed multi-LOD `lod-meta.json` manifest. */
export interface LodMeta {
  readonly version?: number;
  readonly count?: number;
  readonly counts?: readonly number[];
  readonly lodLevels: number;
  readonly model?: string;
  readonly environment?: string;
  readonly filenames: readonly string[];
  readonly tree: LodNode;
}

/** Async file loader supplied to `readLod` (fetch on web, bundle/HTTP on React Native). */
export type Load = (path: string, signal?: AbortSignal) => Promise<Uint8Array>;

/** Options for `read(bytes, options?)`. */
export interface ReadOptions {
  /** Clamps spherical harmonics degree kept from the capture (`0`–`3`). Default all present. */
  readonly degree?: Degree;
  /** Caps splats loaded by uniform subsampling. Default all splats. */
  readonly maxCount?: number;
  /**
   * Decodes the WebP planes of a `.sog` archive on runtimes without `createImageBitmap`.
   * Default `images.decodeBitmap`.
   * @cpu
   */
  readonly decode?: images.Decode;
}

/** Options for `readSog(meta, pictures, options?)`. */
export interface ReadSogOptions {
  /** Clamps spherical harmonics degree kept from the capture (`0`–`3`). Default all present. */
  readonly degree?: Degree;
  /** Caps splats decoded by uniform subsampling. Default `meta.count`. */
  readonly maxCount?: number;
}

/** Options for `readLod(meta, load, options?)`. */
export interface ReadLodOptions {
  /** SH degree kept in the GPU pool (`0`–`3`). Default `1`. */
  readonly degree?: Degree;
  /**
   * Decodes WebP planes on runtimes without `createImageBitmap`. Default `images.decodeBitmap`.
   * @cpu
   */
  readonly decode?: images.Decode;
}

/** @hidden */
export const SOURCE = /* @__PURE__ */ Symbol('typegpu-kit:splats-source');

/** @hidden */
export const LOD = /* @__PURE__ */ Symbol('typegpu-kit:splats-lod');

/** @hidden */
export type InternalSource =
  | {
      readonly kind: 'packed';
      /** Tightly packed `PackedSplat` words (`count * 10` u32s, 40 B/splat). */
      readonly splats: Uint32Array;
      /**
       * Optional inline quantized SH words (`count * SH_WORDS[degree]` u32s, 4 bytes per word,
       * each coefficient byte `(b - 128) / 128`).
       */
      readonly sh?: Uint32Array;
      /** Whether base colour is display-encoded (true for captures, false for `data()`). */
      readonly display: boolean;
      readonly antialiased: boolean;
    }
  | {
      readonly kind: 'sog';
      readonly sourceCount: number;
      readonly sourceBands: 0 | 1 | 2 | 3 | 4;
      readonly antialiased: boolean;
      readonly meta: SogMeta;
      readonly pictures: SogPictures;
    };

/**
 * Opaque splat dataset returned by `data`, `read` and `readSog`. Drop your reference once
 * `create` has uploaded it.
 */
export interface Data {
  readonly count: number;
  readonly degree: Degree;
  /** Framing bounding box (4th–96th percentile of opaque splats for CPU captures, SOG range for SOG). */
  readonly bounds: Bounds;
  /** @hidden */
  readonly [SOURCE]: InternalSource;
}

/** @hidden */
export interface LodLeaf {
  readonly min: readonly [number, number, number];
  readonly max: readonly [number, number, number];
  readonly center: readonly [number, number, number];
  readonly radius: number;
  /** Sparse array indexed by LOD level (`0` finest to `levels - 1` coarsest). */
  readonly lods: readonly (LodRange | undefined)[];
  /** Coarsest available LOD level present on this leaf. */
  readonly coarsest: number;
}

/** @hidden */
export interface InternalLod {
  readonly meta: LodMeta;
  readonly load: Load;
  readonly degree: Degree;
  readonly decode?: images.Decode;
  readonly antialiased: boolean;
  readonly leaves: readonly LodLeaf[];
  readonly coarsestFiles: readonly number[];
  readonly environment?: string;
}

/** Opaque multi-LOD manifest returned by `readLod(meta, load, options?)`. */
export interface Lod {
  readonly count: number;
  readonly degree: Degree;
  readonly levels: number;
  readonly bounds: Bounds;
  /** @hidden */
  readonly [LOD]: InternalLod;
}

/** Options for `splats.create(root, data, options?)`. */
export interface Options {
  /**
   * Optional inverse tone curve applied after `srgbToLinear(saturate(color))` when drawing
   * display-encoded captures into a tone-mapped HDR pass. Default none (decodes display sRGB to
   * linear directly, matching `finish({ tone: null })`). Pass `null` to skip sRGB decoding too.
   * @gpu
   */
  readonly untone?: Tone | null;
  /**
   * Enables Mip-Splatting / EWA antialiasing with determinant opacity compensation (`0.1` px²
   * filter vs `0.3` px² standard dilation). Default follows the capture's metadata (`false` when
   * undeclared).
   */
  readonly antialias?: boolean;
  /**
   * Replaces or culls a splat before projection (`opacity <= 0` culls). Runs once per splat in
   * compute. Default none (zero overhead).
   * @gpu
   */
  readonly edit?: (splat: Splat, index: number) => Splat;
  /**
   * Shades a surviving splat after SH evaluation and decoding. Receives `shading.Point` whose
   * normal is `normalOf(splat)` turned toward the camera. Default none (zero overhead).
   * @gpu
   */
  readonly shade?: (splat: Splat, point: Point) => d.v3f;
  /** Initial cloud transform and display settings. Default `splats.defaults`. */
  readonly settings?: Partial<d.InferInput<typeof Settings>>;
  /** Labels GPU resources and passes in captures. Default none. */
  readonly label?: string;
}

/** Options for `splats.from(root, rows, options)`. */
export interface FromOptions<R> {
  /**
   * Converts one row of `rows` into an unpacked `Splat` in cloud space (pass-space colour).
   * @gpu
   */
  readonly splat: (row: R, index: number) => Splat;
  /** Optional live-row list restricting which rows are projected and sorted. Default all live rows. */
  readonly list?: List;
  /**
   * Shades a surviving splat. Receives `shading.Point` whose normal is `normalOf(splat)` turned
   * toward the camera. Default none.
   * @gpu
   */
  readonly shade?: (splat: Splat, point: Point) => d.v3f;
  /** Initial cloud transform and display settings. Default `splats.defaults`. */
  readonly settings?: Partial<d.InferInput<typeof Settings>>;
  /** Labels GPU resources and passes in captures. Default none. */
  readonly label?: string;
}

/** Options for `splats.stream(root, lod, options)`. */
export interface StreamOptions extends Omit<Options, 'edit'> {
  /** CPU camera view supplying the frustum and eye position for LOD selection. */
  readonly camera: cameras.CpuView;
  /**
   * Maximum splats projected and sorted per frame (rounded up to 256-splat blocks). The resident
   * GPU pool sizes to `1.5×`–`2×` this budget within device storage limits so refinements decode
   * before evicting fallbacks.
   */
  readonly capacity: number;
  /**
   * Replaces or culls a streamed splat before projection (`opacity <= 0` culls). Receives the
   * splat's `Chunk` (`level` and arrival `shown` fade). Default none.
   * @gpu
   */
  readonly edit?: (splat: Splat, chunk: Chunk) => Splat;
  /**
   * Called when a chunk fetch or decode fails after retries. Intentional aborts on `destroy()` are
   * omitted. Default none.
   * @cpu
   */
  readonly onError?: (error: unknown, file: string) => void;
}

/**
 * GPU accessors exposed by a splats instance for `particles`, `picker` and custom kernels. They
 * read splats as stored, before `edit`.
 */
export interface SplatsGpu {
  /** Reads the unpacked cloud-space `Splat` at index `i`. */
  readonly splat: (index: number) => Splat;
  /** Reads the world-space centre of splat `i` (including `settings` transform). */
  readonly position: (index: number) => d.v3f;
  /** Reads the maximum world-space radius of splat `i`. */
  readonly radius: (index: number) => number;
}

/** Projected splat a colour pass sorts and draws, packed for the vertex stage. */
export const ProjectedSplat = /* @__PURE__ */ d.struct({
  center: d.vec2f,
  depth: d.f32,
  radius: d.f32,
  axes: d.vec2u,
  color: d.vec2u,
  world: d.vec3f,
  core: d.f32,
});

/** @hidden */
export const GROUP_MEMBER = /* @__PURE__ */ Symbol('typegpu-kit:splats-group-member');

type Storage<T extends d.AnyWgslData> = TgpuBuffer<d.WgslArray<T>> & StorageFlag;

/** @hidden */
export interface GroupTarget {
  readonly projected: Storage<typeof ProjectedSplat>;
  readonly keys: Storage<d.U32>;
  readonly order: Storage<d.U32>;
}

/** @hidden */
export interface GroupProjection {
  readonly pipeline: TgpuComputePipeline;
  readonly groups: number;
  place(): void;
}

/** @hidden */
export interface GroupMember {
  readonly capacity: number;
  readonly destroyed: boolean;
  project(into: passes.Into, target: GroupTarget, offset: number): GroupProjection;
}

/**
 * Handle returned by `splats.group`: several clouds projected into one buffer and sorted
 * together, so their splats blend in depth order where they overlap.
 */
export interface Group extends Disposable {
  /** Splats across every member, the length of the shared sort buffers. */
  readonly capacity: number;
  /**
   * Compound drawing for colour and depth-only pass descriptions. Add it instead of the members'
   * own drawings: one indirect draw per colour description, each member's own draw in a
   * depth-only one.
   */
  readonly drawing: passes.Compound<d.Infer<typeof Seen>, d.Infer<typeof Corner>>;
  /**
   * Projects, shades, keys and radix-sorts splats for every enabled colour description holding
   * `drawing`. Skip on idle frames to reuse the cached sort order.
   */
  sort(pass: TgpuComputePass): void;
  /** Compiles projection, sort, count and draw pipelines. */
  initAsync(compile?: pipelines.Compile): Promise<void>;
  /** Frees GPU resources. Destroy a group before its members. */
  destroy(): void;
}

/** Handle returned by `splats.create` and `splats.from`. */
export interface Splats extends Group {
  /** Uniform holding cloud translation, scale, rotation, opacity, intensity, solid cutoff and splatScale. */
  readonly settings: TgpuUniform<typeof Settings>;
  /** Instance-bound `'use gpu'` readers for `picker`, `particles` and custom compute passes. */
  readonly gpu: SplatsGpu;
  /** Live source describing the cloud's splat range for `picker` and `lists`. */
  live(): Live;
  /** @hidden */
  readonly [GROUP_MEMBER]: GroupMember;
}

/** Streamed multi-LOD splat cloud returned by `splats.stream`. */
export interface Streamed extends Splats {
  /**
   * Frustum-culls leaves, selects LOD levels within the active budget, schedules async chunk
   * fetches, and records at most one GPU SOG decode into `frame.encoder` when a unit arrives.
   * Returns `true` when the active drawn set changed (useful to gate shadow redraws).
   */
  update(frame: Frame): boolean;
  /** Adjusts the live splat budget up to the `capacity` the stream was created with. */
  setBudget(count: number): void;
  /** Splats currently active in the drawn block table. */
  readonly drawn: number;
  /** Splats currently resident in the GPU page pool. */
  readonly resident: number;
  /** Number of chunk files currently fetching or queued for GPU decode (`0` when settled). */
  readonly loading: number;
  /** Drawn splat counts per LOD level (`0` finest to `levels - 1` coarsest). */
  readonly levels: readonly number[];
}

/** Number of higher-order SH RGB coefficients per splat for each degree (`0`–`3`). */
export const SH_COEFFS = [0, 3, 8, 15] as const;

/** Number of `u32` words holding inline quantized `u8` SH per splat (`0`, `3`, `6`, `12`). */
export const SH_WORDS = [0, 3, 6, 12] as const;

/** Sign multiplier per SH coefficient (`0..14`) when flipping `(x, y, z) -> (x, -y, -z)`. */
export const SH_FLIP_YZ = [-1, -1, 1, -1, 1, 1, -1, 1, -1, 1, -1, -1, 1, -1, 1] as const;
