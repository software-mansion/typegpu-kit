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
import * as pipelines from '../../pipelines.ts';
import type { Tone } from '../../post/tone.ts';
import type { List, Live } from '../../rows.ts';
import type { Point } from '../shading.ts';

type V3 = readonly [number, number, number];

/** Axis-aligned bounding box of a splat cloud in its local coordinates. */
export interface Bounds {
  readonly min: V3;
  readonly max: V3;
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
  /** Peak opacity: `<= 0` culls, above `1` widens a solid plateau core (up to `1.5625`). */
  opacity: d.f32,
  /** Standard deviations along the Gaussian's three local axes. */
  scale: d.vec3f,
  /** Unit orientation quaternion `[x, y, z, w]`. */
  rotation: d.vec4f,
  /** Base or view-evaluated RGB colour. */
  color: d.vec3f,
});

export type Splat = d.InferGPU<typeof Splat>;

/** @internal Packed 40-byte GPU splat shared by captures, SOG decodes and streamed pools. */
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
  /**
   * Largest half-width of a splat's quad, in standard deviations. Its profile ends at the default,
   * `Math.sqrt(8)`. A lower one, such as `2`, leaves out the faintest edges, so less of the screen
   * is drawn over.
   */
  cutoff: d.f32,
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
  cutoff: Math.sqrt(8),
});

/** Per-chunk LOD state passed to `stream`'s `edit(splat, chunk)` hook. */
export const Chunk = /* @__PURE__ */ d.struct({
  /** LOD level of this splat's chunk (`0` is the finest). */
  level: d.u32,
  /** Level-transition fade in `(0, 1]` as a streamed refinement eases in or out. */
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

/**
 * Writes splat coverage as a TAA reactive mask, in red, so edited clouds avoid ghosting. Spread it
 * into a pass's `outputs`, as `{ target: screen.reactive, ...splats.reactive }`. It blends, so the
 * coverage of splats that overlap builds up. The target's format must blend, such as `r8unorm`;
 * `r32float` needs the `float32-blendable` feature.
 */
export const reactive = {
  blend: pipelines.blend.over,
  write: (color: d.v4f) => {
    'use gpu';
    return d.vec4f(color.w, 0, 0, color.w);
  },
};

/**
 * Returns the shortest local axis of `splat` as a unit normal. Its sign follows the rotation alone;
 * the `point.normal` that `shade` receives is this axis turned toward the camera.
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

/**
 * Columnar CPU arrays passed to `splats.data(columns)`, tightly packed per splat. Their order is
 * the index `edit` and `gpu.splat` take. Keep neighbours in space close in it, since a frame leaves
 * out runs of 256 splats that are off screen together.
 */
export interface Columns {
  /** `[x, y, z]` centres. */
  readonly positions: Float32Array;
  /** `[sx, sy, sz]` positive standard deviations. */
  readonly scales: Float32Array;
  /** `[x, y, z, w]` unit quaternions. */
  readonly rotations: Float32Array;
  /** `[r, g, b]` base colours. */
  readonly colors: Float32Array;
  /** Peak opacities (`>= 0`), one per splat. */
  readonly opacities: Float32Array;
  /** Interleaved higher-order SH (`[c0.r, c0.g, c0.b, c1.r, ...]`), 3, 8 or 15 coefficients each. */
  readonly sh?: Float32Array;
  /** Whether the source was trained with Mip-Splatting / EWA antialiasing. Default `false`. */
  readonly antialiased?: boolean;
}

interface SogPlane {
  readonly files?: readonly string[];
}

interface SogCodebook extends SogPlane {
  readonly codebook: readonly number[];
}

/** PlayCanvas SOG v2 or v3 `meta.json` descriptor. */
export interface SogMeta {
  readonly version: number;
  readonly count: number;
  readonly model?: string;
  readonly means: SogPlane & { readonly mins: readonly number[]; readonly maxs: readonly number[] };
  readonly scales: SogCodebook;
  readonly quats?: SogPlane;
  readonly sh0: SogCodebook;
  /** Palette of `count` entries holding `bands` (`1`–`4`) spherical harmonics bands. */
  readonly shN?: SogCodebook & { readonly count: number; readonly bands: number };
}

/** Decoded SOG v2/v3 texture planes passed to `readSog`. */
export interface SogPictures {
  readonly meansL: images.Picture;
  readonly meansU: images.Picture;
  readonly quats: images.Picture;
  readonly scales: images.Picture;
  readonly sh0: images.Picture;
  readonly shN?: { readonly labels: images.Picture; readonly centroids: images.Picture };
}

/** PlayCanvas streamed SOG (`lod-meta.json`) leaf level entry. */
export interface LodRange {
  readonly file: number;
  readonly offset: number;
  readonly count: number;
}

/** Spatial tree node in a PlayCanvas `lod-meta.json` manifest. */
export interface LodNode {
  readonly bound: { readonly min: readonly number[]; readonly max: readonly number[] };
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

/** Options for `readSog(meta, pictures, options?)`. */
export interface ReadSogOptions {
  /** Clamps spherical harmonics degree kept from the capture (`0`–`3`). Default all present. */
  readonly degree?: Degree;
  /** Caps splats decoded by uniform subsampling. Default all splats. */
  readonly maxCount?: number;
}

/** Options for `read(bytes, options?)`. */
export interface ReadOptions extends ReadSogOptions {
  /**
   * Decodes the WebP planes of a `.sog` archive on runtimes without `createImageBitmap`.
   * Default `images.decodeBitmap`.
   * @cpu
   */
  readonly decode?: images.Decode;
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
export const LOD = /* @__PURE__ */ Symbol('typegpu-kit:splats-lod');

/** @hidden */
export type InternalSource =
  | {
      readonly kind: 'packed';
      /** `PackedSplat` words and optional inline SH bytes from `quantizeSh`. */
      readonly splats: Uint32Array;
      readonly sh?: Uint32Array;
      /** Whether base colour is display-encoded (captures) rather than linear (`data()`). */
      readonly display: boolean;
      readonly antialiased: boolean;
    }
  | {
      readonly kind: 'sog';
      readonly sourceBands: 0 | 1 | 2 | 3 | 4;
      readonly antialiased: boolean;
      readonly meta: SogMeta;
      readonly pictures: SogPictures;
    };

/**
 * Splat dataset returned by `data`, `read` and `readSog`. It is plain data, so a worker can read a
 * capture and post it. Pass it to `close` and drop it once `create` uploads it.
 */
export interface Data {
  readonly count: number;
  readonly degree: Degree;
  /** Framing box: 4th–96th percentile of opaque splats for CPU captures, the SOG range for SOG. */
  readonly bounds: Bounds;
  /** @hidden */
  readonly source: InternalSource;
}

/** @hidden */
export interface LodLeaf extends Bounds {
  readonly center: V3;
  readonly radius: number;
  /** Ranges by LOD level, `0` finest, and the coarsest level present. */
  readonly lods: readonly (LodRange | undefined)[];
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
   * Inverse tone curve applied after `srgbToLinear(saturate(color))` for display-encoded captures
   * in a tone-mapped HDR pass. Default none, matching `finish({ tone: null })`. `null` skips sRGB
   * decoding too.
   * @gpu
   */
  readonly untone?: Tone | null;
  /**
   * Enables Mip-Splatting / EWA antialiasing with determinant opacity compensation. Default
   * follows the capture's metadata (`false` when undeclared).
   */
  readonly antialias?: boolean;
  /**
   * Replaces or culls (`opacity <= 0`) a splat before projection, once per splat. `read` reorders a
   * PLY, SPZ or `.splat` file's splats, so `index` counts them in that order. Default none.
   * @gpu
   */
  readonly edit?: (splat: Splat, index: number) => Splat;
  /**
   * Shades a surviving splat after SH and decoding; `point.normal` is `normalOf(splat)` turned
   * toward the camera. Default none.
   * @gpu
   */
  readonly shade?: (splat: Splat, point: Point) => d.v3f;
  /** Initial cloud transform and display settings. Default `splats.defaults`. */
  readonly settings?: Partial<d.InferInput<typeof Settings>>;
  /** Labels GPU resources and passes in captures. Default none. */
  readonly label?: string;
}

/** Options for `splats.from(root, rows, options)`. */
export interface FromOptions<R> extends Pick<Options, 'shade' | 'settings' | 'label'> {
  /**
   * Converts one row of `rows` into an unpacked `Splat` in cloud space (pass-space colour).
   * @gpu
   */
  readonly splat: (row: R, index: number) => Splat;
  /** Live-row list restricting which rows are projected and sorted. Default all live rows. */
  readonly list?: List;
}

/** Options for `splats.stream(root, lod, options)`. */
export interface StreamOptions extends Omit<Options, 'edit'> {
  /** CPU camera view supplying the frustum and eye position for LOD selection. */
  readonly camera: cameras.CpuView;
  /**
   * The most splats in view that leaves refine up to. The coarsest level always draws, off screen
   * outside this count, and fades between levels add up to a quarter. The resident pool holds
   * twice this and the largest file, or more where files are large, within device storage limits.
   */
  readonly capacity: number;
  /**
   * Replaces or culls (`opacity <= 0`) a streamed splat, given its `Chunk`. Default none.
   * @gpu
   */
  readonly edit?: (splat: Splat, chunk: Chunk) => Splat;
  /**
   * Called once a chunk fails three times in a row, or can't fit the pool. A chunk that fails is
   * fetched again after longer and longer waits, up to 30 seconds. Default none.
   * @cpu
   */
  readonly onError?: (error: unknown, file: string) => void;
}

/** GPU readers for `particles`, `picker` and custom kernels, reading splats as stored. */
export interface SplatsGpu {
  /** Reads the unpacked cloud-space `Splat` at index `i`, in the order `edit` counts them. */
  readonly splat: (index: number) => Splat;
  /** Reads the world-space centre of splat `i`. */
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

/**
 * A member's indirect dispatch, and how many runs are on screen up to it. Separate numbers and not a
 * vector, since writing one component of a vector may touch the others, which more lanes read.
 *
 * @internal
 */
export const Work = /* @__PURE__ */ d.struct({ x: d.u32, y: d.u32, z: d.u32, w: d.u32 });

type Storage<T extends d.AnyWgslData> = TgpuBuffer<d.WgslArray<T>> & StorageFlag;

/** @internal What a cloud without hooks projects from that can change, packed to compare. */
export const Inputs = /* @__PURE__ */ d.arrayOf(d.vec4f, 11);

/** @hidden */
export interface GroupTarget {
  /**
   * The splats of the runs on screen, packed to the front, then a row per run of every member, then
   * a row per member. Of the rows for runs, `g` holds the `g`-th run on screen and where its splats
   * go in `axes`, and `w` holds which of the `w`-th 32 runs are on screen in `color.x`, as bits. A
   * member's row repeats the first two numbers of its `work` in `axes`. They share the buffer since
   * shading hooks need the projection's other bindings.
   */
  readonly projected: Storage<typeof ProjectedSplat>;
  /** Where the members' rows start. */
  readonly states: number;
  readonly keys: Storage<d.U32>;
  readonly order: Storage<d.U32>;
  /**
   * Each member's dispatch: its runs on screen, 1 or, in a frame that keeps the last order, 0, and
   * 1. The last number counts the runs on screen up to and including this member.
   */
  readonly work: Storage<typeof Work>;
  /** Each member's inputs in the last frame. */
  readonly seen: Storage<typeof Inputs>;
  /** Whether any member is `live`, so that every frame projects and sorts. */
  readonly live: boolean;
}

/** @hidden */
export interface GroupProjection {
  /** Marks the runs on screen, then lists them and compares inputs. */
  readonly cull: readonly { readonly pipeline: TgpuComputePipeline; readonly groups: number }[];
  readonly pipeline: TgpuComputePipeline;
  /** Workgroups for a small cloud, those past its last run return at once. Else as `work` says. */
  readonly groups?: number;
  place(): void;
}

/** @hidden */
export interface GroupMember {
  readonly capacity: number;
  /** Whether hooks or rows can change what the cloud draws unseen by the comparison with the last frame. */
  readonly live: boolean;
  /** Projects as member `index`, whose rows of runs start at `firstRow`. */
  project(into: passes.Pass, target: GroupTarget, firstRow: number, index: number): GroupProjection;
}

/** Several clouds projected into one buffer and sorted together, blending in depth order. */
export interface Group extends Disposable {
  /** Splats across every member. */
  readonly capacity: number;
  /**
   * Draws every member, added instead of their own drawings: one indirect draw in a pass with
   * colour, each member's own draw in one of depth alone.
   */
  readonly drawing: passes.Drawing<Corner>;
  /**
   * Projects, shades and sorts splats for every enabled colour pass. Call it every frame:
   * while the camera, target size, settings and stream hold still it keeps the last order. With
   * hooks or table rows in any member it always runs, so skip it while what they read holds still.
   */
  sort(pass: TgpuComputePass): void;
  /** Compiles projection, sort, count and draw pipelines. */
  initAsync(compile?: pipelines.Compile): Promise<void>;
  /** Frees GPU resources. Destroy a group before its members. */
  destroy(): void;
}

/** Handle returned by `splats.create` and `splats.from`. */
export interface Splats extends Group {
  /** Cloud translation, scale, rotation, opacity, intensity, solid cutout, splatScale and cutoff. */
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
   * Culls leaves, picks LOD levels within the budget, schedules fetches and records at most one
   * SOG decode into `frame.encoder`. Returns `true` when the drawn set changed.
   */
  update(frame: Frame): boolean;
  /**
   * Sets how many splats in view leaves refine up to, at most the `capacity` option. The coarsest
   * level always draws.
   */
  setBudget(count: number): void;
  /** Splats currently active in the drawn block table. */
  readonly drawn: number;
  /** Splats currently resident in the GPU page pool. */
  readonly resident: number;
  /** Chunk files fetching or queued for decode (`0` when settled). */
  readonly loading: number;
  /** Drawn splat counts per LOD level (`0` finest to `levels - 1` coarsest). */
  readonly levels: readonly number[];
}

/** Higher-order SH RGB coefficients, and `u32` words of inline `u8` SH, per splat by degree. */
export const SH_COEFFS = [0, 3, 8, 15] as const;
export const SH_WORDS = [0, 3, 6, 12] as const;
/**
 * The largest SH coefficient a `u8` holds. Bytes store its signed square root, which keeps steps
 * fine near zero, where nearly all coefficients lie, and still reaches the few beyond 1.
 */
export const SH_LIMIT = 4;

/** Sign per SH coefficient when flipping `(x, y, z) -> (x, -y, -z)`. */
export const SH_FLIP_YZ = [-1, -1, 1, -1, 1, 1, -1, 1, -1, 1, -1, -1, 1, -1, 1] as const;
