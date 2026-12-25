import { unfilled, type Inject } from '../inject.ts';
import { meshes } from '../geometry/index.ts';
import {
  d,
  std,
  tgpu,
  type IndexFlag,
  type StorageFlag,
  type TgpuBindGroup,
  type TgpuBuffer,
  type TgpuRoot,
} from 'typegpu';
import { mat4d } from 'wgpu-matrix';
import { octDecode, octEncode, type Material, type Point, type Shaded } from './shading.ts';
import { ordered, orderedOnCpu, unordered } from './ordered.ts';
import * as workgroup from '../workgroup.ts';
import { createTextures, keepsSecondSet, type TexturesData } from './textures.ts';
import type { Decode, ImageSource } from '../images.ts';
import type { SkinData } from './skins.ts';

export type { Decode };

/**
 * This layout binds mesh textures, a sampler and sampling settings through
 * `pool.texturesOf(index)`, to the fragment stage. Use it in custom fragment shaders that sample
 * textures, as `materials.textured` does.
 */
export { layout as textureLayout, Reading, TextureUvs } from './textures.ts';

export type { SamplerData, TextureData, TexturesData, TextureTransformData } from './textures.ts';

/**
 * This type accepts indexed or unindexed geometry from `@typegpu/kit/geometry` with the standard
 * vertex struct.
 */
export type Shape = meshes.Geometry<typeof meshes.Vertex>;

type Rgb = [r: number, g: number, b: number];

/**
 * These factors set the default instance material. Shapes use white chalk; model meshes use
 * their material factors. Mesh textures multiply the factors.
 */
export interface Factors {
  /** Holds colour in linear colour space. */
  readonly color: Rgb;
  readonly roughness: number;
  readonly metallic: number;
  /** Holds emitted light in linear colour space. */
  readonly emission: Rgb;
  readonly opacity: number;
}

/**
 * This schema holds a unit quaternion, position and scale per axis. Instance transforms use
 * world space; joint transforms use parent space.
 */
export const Placement = d.struct({ rotation: d.vec4f, position: d.vec3f, scale: d.vec3f });
export type Placement = d.InferGPU<typeof Placement>;

/** This schema describes a sphere around an instance, which culling tests. */
export const Sphere = d.struct({ center: d.vec3f, radius: d.f32 });
export type Sphere = d.InferGPU<typeof Sphere>;

/** This type describes a vertex as `vertexAt` decodes it. */
export type Vertex = d.InferGPU<typeof meshes.Vertex>;

/**
 * What a mesh shows in place of its triangles' own surface, in every pass and for every kind that
 * draws it: an impostor's card, a traced sphere or ground with depth. A kind's `material` runs on
 * what it shows. `row` is the instance's slot, which the getters of its kind read.
 */
export interface Surface {
  /**
   * Moves a vertex in object space, in place of the kind's `deform`, such as to turn a card towards
   * the camera. The pixel's point gets its `uv`, which can hold two numbers of your own. Default
   * the kind's.
   * @gpu
   */
  readonly deform?: (vertex: Vertex, where: Placement, row: number) => Vertex;
  /**
   * Returns what a pixel shows. `point` is the point on the mesh and `base` the look of the instance
   * and its mesh. The colour pass shades the returned point at the mesh's depth, and a shadow pass
   * writes the point's own. With multisampling its coverage picks a share of the samples;
   * otherwise pixels below one half are discarded.
   * @gpu
   */
  readonly show: (point: Point, where: Placement, base: Material, row: number) => Shaded;
  /**
   * Says that `show` always covers the whole pixel, so depth can hide a pixel before it runs.
   * Default false.
   */
  readonly solid?: boolean;
}

export interface AddOptions {
  /** Replaces the surface of the item's meshes. Default none. */
  readonly surface?: Surface;
  /**
   * Binds this group where the meshes' textures would go, for `surface` to read. Default their
   * textures.
   */
  readonly group?: TgpuBindGroup;
}

/** This type describes one mesh of a pool: its ranges, its material and how it draws. */
export interface Mesh {
  /** Gives the pool index, as hooks read it from `pixel.mesh`. */
  readonly index: number;
  readonly firstIndex: number;
  readonly indexCount: number;
  readonly baseVertex: number;
  readonly vertexCount: number;
  readonly material: Factors;
  /** Indicates whether the mesh has joints and weights, which `poses.skinned` follows. */
  readonly skinned: boolean;
  /**
   * Indicates whether back faces draw and receive light from their side, as specified by glTF
   * `doubleSided`.
   */
  readonly doubleSided: boolean;
  /** Indicates whether the material discards pixels below its alpha cutoff. */
  readonly masked: boolean;
  /** Indicates whether the mesh reads textures because its material names one or masks alpha. */
  readonly textured: boolean;
  /** Holds the surface it was added with, which replaces its own. */
  readonly surface?: Surface;
}

/** One mesh of a model at one level of detail, which a renderer draws with one command. */
export interface Part {
  /** Gives the part's index in the pool, from 0 to 255. */
  readonly index: number;
  readonly mesh: Mesh;
  /** Gives the level of detail, 0 for the nearest. */
  readonly level: number;
  /** Indicates whether the part shares a crossfade with another level. */
  readonly fades: boolean;
}

/** This model is what one instance shows: its meshes, and coarser ones further away. */
export interface Model {
  /** Gives the pool index stored by instances. */
  readonly index: number;
  /** Lists the nearest level's meshes, one per material. */
  readonly meshes: readonly Mesh[];
  /** Lists every level's meshes, the nearest level first. */
  readonly parts: readonly Part[];
  /**
   * Resolves when all textures have decoded and uploaded, at once for a model whose materials
   * name none. Until then, meshes draw without textures. Rejects if image decoding fails or the
   * pool is destroyed before upload.
   */
  readonly ready: Promise<void>;
}

/** This type describes the glTF metallic-roughness material returned by `gltf.read`. */
export interface MaterialData {
  /** Names the material, as in its file or `''` from `gltf.read`. The pool ignores it. */
  readonly name?: string;
  /** Holds linear colour channels and alpha. */
  readonly color: readonly [r: number, g: number, b: number, a: number];
  readonly roughness: number;
  readonly metallic: number;
  /** Holds emitted light in linear colour space. */
  readonly emission: readonly [r: number, g: number, b: number];
  readonly textures: TexturesData;
  /** Scales the x and y components of the normal texture. Default 1. */
  readonly normalScale?: number;
  /** Sets how much the occlusion texture darkens, from 0 for none to 1 for all of it. Default 1. */
  readonly occlusionStrength?: number;
  /**
   * Selects glTF alpha handling. `'mask'` discards pixels when colour alpha times texture alpha
   * is below `alphaCutoff`. Renderers treat `'blend'` as `'opaque'` unless their own blending
   * option is enabled. Default `'opaque'`.
   */
  readonly alpha?: 'opaque' | 'mask' | 'blend';
  /** Sets the alpha threshold below which masked pixels are discarded. Default 0.5. */
  readonly alphaCutoff?: number;
  /** Enables back-face rendering. Default false. */
  readonly doubleSided?: boolean;
}

/** This type accepts a 32-bit scalar or vector for an extra vertex attribute. */
export type ExtraType =
  | d.F32
  | d.U32
  | d.I32
  | d.Vec2f
  | d.Vec3f
  | d.Vec4f
  | d.Vec2u
  | d.Vec3u
  | d.Vec4u
  | d.Vec2i
  | d.Vec3i
  | d.Vec4i;

/** These names and types declare extra pool attributes, for example `{ tint: d.vec4f }`. */
export type Extras = Record<string, ExtraType>;

type ArrayOf<T> = T extends d.F32 | d.Vec2f | d.Vec3f | d.Vec4f
  ? Float32Array
  : T extends d.U32 | d.Vec2u | d.Vec3u | d.Vec4u
    ? Uint32Array
    : Int32Array;

/**
 * These arrays hold extra attributes in vertex order. A `d.vec4f` needs four floats per vertex.
 * The pool keeps attributes named in `extra` and drops the others.
 */
export type ExtraData<E extends Extras = {}> = { readonly [K in keyof E]?: ArrayOf<E[K]> } & {
  readonly [name: string]: Float32Array | Uint32Array | Int32Array | undefined;
};

/**
 * These functions read extra attributes for vertex `i`, as `vertexAt` reads standard attributes.
 */
export type ExtraReaders<E extends Extras> = {
  readonly [K in keyof E]: (i: number) => d.InferGPU<E[K]>;
};

/** This type describes mesh arrays returned by `gltf.read`. */
export interface MeshData<E extends Extras = {}> {
  /** Holds three position floats per vertex. */
  readonly positions: Float32Array;
  /** Holds three normal floats per vertex. */
  readonly normals: Float32Array;
  /** Holds two texture coordinates per vertex. */
  readonly uvs: Float32Array;
  /**
   * Holds a second uv set, two coordinates per vertex, such as glTF's `TEXCOORD_1` for a lightmap.
   * Textures with `uvSet: 1` read it. Default none.
   */
  readonly uvs1?: Float32Array;
  /** Holds three indices per triangle, counter-clockwise when viewed from the front. */
  readonly indices: Uint32Array;
  readonly material: MaterialData;
  /**
   * Holds four joint indices per vertex. Indices refer to the skin joints and cannot exceed 255.
   */
  readonly joints?: Uint16Array;
  /** Holds four weights per vertex, corresponding to `joints` and summing to 1. */
  readonly weights?: Float32Array;
  /**
   * Supplies extra vertex attributes, such as glTF vertex colours in `color`. Default none,
   * which reads as zero in pools that keep these attributes.
   */
  readonly extra?: ExtraData<E>;
}

/**
 * This type describes a model returned by `gltf.read`, with one mesh per material and its
 * images.
 */
export interface ModelData<E extends Extras = {}> {
  /** Lists the meshes, each with its material. */
  readonly meshes: readonly MeshData<E>[];
  /** Holds the images that material textures reference by index. */
  readonly images: readonly ImageSource[];
  /**
   * Holds the joints the meshes follow, which tell `poses.around` how far their vertices stand
   * from them. Default none, which leaves posed instances always visible.
   */
  readonly skin?: SkinData;
}

export interface Options<E extends Extras = {}> {
  /**
   * Declares custom vertex attributes, for example `{ tint: d.vec4f }`. Model meshes supply
   * their data in `extra`; shaders read it through `pool.extra.tint(i)`. These attributes use a
   * separate buffer with one struct per vertex. Shapes read as zero. Default none.
   */
  readonly extra?: E;
  /**
   * Leaves room for this many vertices and indices added after the first pipeline compiles, when
   * the pool allocates its buffers. Default none, so add every model before you compile.
   */
  readonly room?: { readonly vertices: number; readonly indices: number };
  /**
   * Decodes encoded images when `createImageBitmap` is unavailable. The pool decodes Radiance HDR,
   * `images.HDR`, itself on any thread. On React Native,
   * react-native-webgpu supplies it only on the JS thread. Worklet runtimes, including hosted
   * scenes, need this function or images decoded already, as bitmaps from `images.decodeBitmap` on
   * the JS thread or as `{ width, height, pixels }`. Default `createImageBitmap`.
   * @cpu
   */
  readonly decode?: Decode;
  /**
   * Sets the texture sample count at grazing angles, up to 16. More samples sharpen distant
   * surfaces at the cost of memory reads. A sampler with nearest filtering uses one sample.
   * Default 1.
   */
  readonly anisotropy?: number;
}

/** Says from where a coarser level replaces the one before it. */
export interface LodOptions {
  /** Sets the distance from the eye where the coarser level takes over. */
  readonly from: number;
  /** Sets the width of the crossfade around `from`. Default 0, which switches at once. */
  readonly fade?: number;
}

export interface MeshPool<E extends Extras = {}> extends Disposable {
  /** Lists added meshes by pool index. */
  readonly meshes: readonly Mesh[];
  /** Lists added models by pool index. */
  readonly models: readonly Model[];
  /** Lists what the pool's models draw, by part index. */
  readonly parts: readonly Part[];
  /** Holds all mesh indices, relative to each mesh `baseVertex`. Throws while the pool is empty. */
  readonly indices: TgpuBuffer<d.WgslArray<d.U32>> & IndexFlag & StorageFlag;
  /**
   * Adds a shape, or a model such as `gltf.read` returns, and decodes its images in the
   * background. The pool sizes its buffers to what it holds when the first pipeline that reads it
   * compiles, uploads the models and bakes the shapes then, so what a shape reads must live until
   * then. Meshes that hold the same arrays share their vertices. Throws past 256 meshes, for a texture
   * of a missing image, and once the buffers exist, without `room` or for the pool's first joints or
   * `uvs1`.
   */
  add(item: Shape | ModelData<E>, options?: AddOptions): Model;
  /** Makes one model of several that share a place and a pose, such as a figure and its sword. */
  group(models: readonly Model[]): Model;
  /**
   * Draws `coarse` in place of `model` from a distance on, in renderers with `cull`. Add levels
   * from near to far, up to four with the model itself.
   */
  lod(model: Model, coarse: Model, options: LodOptions): void;
  /** Reads this pool's extra attributes at vertex `i` without a pipeline fill. */
  readonly extra: ExtraReaders<E>;
  /** Fills mesh resources for pipelines created from the configuration you pipe it into. */
  inject(): Inject;
  /**
   * Returns the texture bind group for mesh `index`. Bind it in the pass before calling
   * `materials.textured`. Untextured meshes and pending uploads share the fallback group.
   */
  texturesOf(index: number): TgpuBindGroup;
  /**
   * Sets the box of mesh `index`, in a kernel of yours that measures what the mesh's `surface`
   * shows. Culling and `boundsOf` read it.
   * @gpu
   */
  readonly enclose: (index: number, low: d.v3f, high: d.v3f) => void;
  /** Destroys the buffers and textures. */
  destroy(): void;
}

/** The most levels of detail a model has. */
export const LODS = 4;
/** The most meshes, models and parts a pool holds, which the top byte of an instance index names. */
export const MOST = 256;

const WORKGROUP = 64;
const NEVER = 3.4e38;
/** Reaches past every camera, and stays finite as a pose stretches it. */
const ANYWHERE = 1e30;

const boxes = workgroup.bounds(d.vec3f);
const enclose = workgroup.reduce(boxes, WORKGROUP);

const empty = unfilled("the mesh pool's vertices", 'pool', 'a `meshPool.create`');

const positions = tgpu.accessor(d.arrayOf(d.f32), empty);
const attributes = tgpu.accessor(d.arrayOf(d.vec2u), empty);
/** Two full floats per vertex, because half floats miss lightmap texels at 4096 texels. */
const secondUvs = tgpu.accessor(d.arrayOf(d.vec2f), empty);
/** Each vertex packs four byte-sized joint indices and four `unorm8x4` weights into two words. */
const influences = tgpu.accessor(d.arrayOf(d.vec2u), empty);
/**
 * Each mesh stores six floats in `ordered` bit form, with minimum x, y and z followed by maximum
 * x, y and z.
 */
const extents = tgpu.accessor(d.arrayOf(d.u32), empty);

/** This schema holds a part's material, its mesh and the distances its level spans. */
export const PartData = d
  .struct({
    color: d.vec3f,
    roughness: d.f32,
    emission: d.vec3f,
    metallic: d.f32,
    opacity: d.f32,
    mesh: d.u32,
    near: d.f32,
    far: d.f32,
    /** Holds the crossfade widths around `near` and `far`. */
    fadeNear: d.f32,
    fadeFar: d.f32,
    /** Holds how far from the hull of its joints a vertex can end up, or 0 without joints. */
    reach: d.f32,
  })
  .$name('Part');
const PART_WORDS = d.sizeOf(PartData) / 4;
const partData = tgpu.accessor(d.arrayOf(PartData, MOST), empty);
/** Each model's levels, a first part and a count shifted by 16 per level. */
const levelData = tgpu.accessor(d.arrayOf(d.vec4u, MOST), empty);

/** Reads the material, mesh and distances of part `index`. */
export const partAt = (index: number) => {
  'use gpu';
  return PartData(partData.$[index]);
};

/** Returns the first part and the number of parts of a model's level. */
export const partsOf = (model: number, level: number) => {
  'use gpu';
  const packed = levelData.$[model][level];
  return d.vec2u(packed & 0xffff, packed >>> 16);
};

/** This schema describes a mesh-space box by its centre and half-size along each axis. */
export const Box = d.struct({ center: d.vec3f, half: d.vec3f });

/** This schema holds four joint indices and their weights, which sum to 1. */
export const Influences = d.struct({ joints: d.vec4u, weights: d.vec4f });

const CHALK: Factors = {
  color: [1, 1, 1],
  roughness: 1,
  metallic: 0,
  emission: [0, 0, 0],
  opacity: 1,
};

const half = (() => {
  const float = new Float32Array(1);
  const bits = new Uint32Array(float.buffer);

  return (value: number) => {
    float[0] = value;
    const x = bits[0];
    const sign = (x >>> 16) & 0x8000;
    const exponent = ((x >>> 23) & 0xff) - 112;
    const mantissa = x & 0x7fffff;

    if (exponent >= 31) return sign | 0x7c00;
    if (exponent <= 0) {
      if (exponent < -10) return sign;
      return sign | ((((mantissa | 0x800000) >>> (1 - exponent)) + 0x1000) >>> 13);
    }

    return sign | ((exponent << 10) + ((mantissa + 0x1000) >>> 13));
  };
})();

const snorm16 = (value: number) =>
  Math.floor(0.5 + 32767 * Math.min(Math.max(value, -1), 1)) & 0xffff;

function layoutOf(type: ExtraType) {
  const components = 'componentCount' in type ? type.componentCount : 1;
  const scalar = 'primitive' in type ? type.primitive.type : type.type;
  const array = scalar === 'f32' ? Float32Array : scalar === 'u32' ? Uint32Array : Int32Array;
  return { components, array };
}

/** Pack four weights in 255ths and preserve their total of 255 so unpacked weights sum to 1. */
function packInfluences(joints: Uint16Array, weights: Float32Array) {
  const out = new Uint32Array(joints.length / 2);
  const shares = [0, 0, 0, 0];
  const behind = [0, 0, 0, 0];

  for (let i = 0; i < joints.length / 4; i++) {
    // Distribute remaining 255ths to weights with the largest rounding loss to preserve the
    // total
    let left = 255;
    for (let k = 0; k < 4; k++) {
      const exact = weights[i * 4 + k] * 255;
      shares[k] = Math.floor(exact);
      behind[k] = exact - shares[k];
      left -= shares[k];
    }
    for (; left > 0; left--) {
      const most = behind.indexOf(Math.max(...behind));
      shares[most] = shares[most] + 1;
      behind[most] = -1;
    }

    const at = i * 4;
    out[i * 2] =
      (joints[at] | (joints[at + 1] << 8) | (joints[at + 2] << 16) | (joints[at + 3] << 24)) >>> 0;
    out[i * 2 + 1] = (shares[0] | (shares[1] << 8) | (shares[2] << 16) | (shares[3] << 24)) >>> 0;
  }
  return out;
}

interface Field {
  readonly name: string;
  /** Measures the offset in 4-byte words. */
  readonly offset: number;
  readonly components: number;
}

function packExtras(
  mesh: Omit<MeshData<Extras>, 'material'>,
  fields: readonly Field[],
  stride: number,
) {
  const vertexCount = mesh.positions.length / 3;
  const words = new Uint32Array((vertexCount * stride) / 4);

  for (const { name, offset, components } of fields) {
    const data = mesh.extra?.[name];
    if (!data) continue;
    const bits = new Uint32Array(data.buffer, data.byteOffset, data.length);
    for (let v = 0; v < vertexCount; v++) {
      const at = (v * stride) / 4 + offset;
      for (let c = 0; c < components; c++) words[at + c] = bits[v * components + c];
    }
  }
  return words;
}

function typeFor(data: Float32Array | Uint32Array | Int32Array, count: number) {
  const scalar = data instanceof Float32Array ? 'f' : data instanceof Uint32Array ? 'u' : 'i';
  const components = data.length / count;
  return components === 1 ? `d.${scalar}32` : `d.vec${components}${scalar}`;
}

/** Reports whether every component is 1 within 1/255, colours that multiply nothing. */
function allWhite(data: Float32Array | Uint32Array | Int32Array) {
  if (!(data instanceof Float32Array)) return false;
  for (let i = 0; i < data.length; i++) {
    if (Math.abs(data[i] - 1) > 1 / 255) return false;
  }
  return true;
}

/** Initialize minima above all vertex values and maxima below them for atomic bounds updates. */
const EMPTY_BOX = new Uint32Array([0xffffffff, 0xffffffff, 0xffffffff, 0, 0, 0]);
const BOX_BYTES = 24;

function boxOf(points: Float32Array) {
  const least = [Infinity, Infinity, Infinity];
  const most = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < points.length; i++) {
    const axis = i % 3;
    least[axis] = Math.min(least[axis], points[i]);
    most[axis] = Math.max(most[axis], points[i]);
  }
  return Uint32Array.from([...least, ...most], orderedOnCpu);
}

/**
 * How far from the hull of its joints a vertex can end up, or 0 without joints: the distances to the
 * joints that move it, averaged by their weights.
 */
function reachOf({ positions: points, joints, weights }: MeshData<Extras>, skin?: SkinData) {
  if (!joints || !weights) return 0;
  const binds = skin?.joints.map(({ inverseBind }) => mat4d.inverse(inverseBind));
  let reach = 0;
  let mean = 0;
  for (let i = 0; i < joints.length; i++) {
    if (i % 4 === 0) mean = 0;
    if (weights[i] === 0) continue;
    const bind = binds?.[joints[i]];
    if (!bind) return ANYWHERE;
    const at = Math.floor(i / 4) * 3;
    const x = points[at] - bind[12];
    const y = points[at + 1] - bind[13];
    const z = points[at + 2] - bind[14];
    mean += weights[i] * Math.hypot(x, y, z);
    reach = Math.max(reach, mean);
  }
  return Number.isFinite(reach) ? reach : ANYWHERE;
}

function pack(normals: Float32Array, uvs: Float32Array) {
  const out = new Uint32Array((normals.length / 3) * 2);

  for (let i = 0; i < normals.length / 3; i++) {
    const x = normals[i * 3];
    const y = normals[i * 3 + 1];
    const z = normals[i * 3 + 2];
    const length = Math.abs(x) + Math.abs(y) + Math.abs(z) || 1;
    let u = x / length;
    let v = y / length;
    if (z < 0) {
      const folded = (1 - Math.abs(v)) * (u >= 0 ? 1 : -1);
      v = (1 - Math.abs(u)) * (v >= 0 ? 1 : -1);
      u = folded;
    }

    out[i * 2] = snorm16(u) | (snorm16(v) << 16);
    out[i * 2 + 1] = half(uvs[i * 2]) | (half(uvs[i * 2 + 1]) << 16);
  }
  return out;
}

/**
 * Reads only the position of pool vertex `i`, for depth-only passes. It uses the same indexing
 * and injection as `vertexAt`.
 */
export const positionAt = (i: number) => {
  'use gpu';
  const at = i * 3;
  return d.vec3f(positions.$[at], positions.$[at + 1], positions.$[at + 2]);
};

/**
 * Decodes pool vertex `i` into an `@typegpu/kit/geometry` vertex. In a mesh draw, the vertex index
 * already includes `baseVertex`. Create calling shaders from `root.pipe(pool.inject())`.
 */
export const vertexAt = (i: number) => {
  'use gpu';
  const packed = attributes.$[i];

  return meshes.Vertex({
    position: positionAt(i),
    normal: octDecode(std.unpack2x16snorm(packed.x)),
    uv: std.unpack2x16float(packed.y),
  });
};

/**
 * Reads the second uv set of pool vertex `i`, or zero when no mesh of the pool has one. It uses
 * the same indexing and injection as `vertexAt`.
 */
export const uv1At = (i: number) => {
  'use gpu';
  if (keepsSecondSet.$()) return d.vec2f(secondUvs.$[i]);
  return d.vec2f();
};

/**
 * Reads joints and weights for skinned vertex `i`. Create calling shaders from
 * `root.pipe(pool.inject())` with a pool that contains a skinned model.
 */
export const influencesAt = (i: number) => {
  'use gpu';
  const packed = influences.$[i];
  const joints = packed.x;
  return Influences({
    joints: d.vec4u(joints & 0xff, (joints >>> 8) & 0xff, (joints >>> 16) & 0xff, joints >>> 24),
    weights: std.unpack4x8unorm(packed.y),
  });
};

/**
 * Returns the bounding box of mesh `index` in mesh space. Shapes compute it during baking;
 * models compute it when added. Create calling shaders from `root.pipe(pool.inject())`.
 */
export const boundsOf = (index: number) => {
  'use gpu';
  const at = d.u32(index) * 6;
  const low = d.vec3f(
    unordered(extents.$[at]),
    unordered(extents.$[at + 1]),
    unordered(extents.$[at + 2]),
  );
  const high = d.vec3f(
    unordered(extents.$[at + 3]),
    unordered(extents.$[at + 4]),
    unordered(extents.$[at + 5]),
  );

  return Box({ center: (low + high) * 0.5, half: (high - low) * 0.5 });
};

/** Checks what would draw another mesh's vertices or read nothing. */
function check(model: ModelData<Extras>) {
  if (model.meshes.length === 0) throw new Error('The model has no meshes.');
  for (const [
    i,
    { positions: points, normals, uvs, indices, material },
  ] of model.meshes.entries()) {
    const count = points.length / 3;
    if (normals.length !== count * 3 || uvs.length !== count * 2) {
      throw new Error(
        `Mesh ${i} of the model has ${count} positions, ${normals.length / 3} normals and ${uvs.length / 2} uvs.`,
      );
    }
    const past = indices.find((index) => index >= count);
    if (past !== undefined) {
      throw new Error(
        `Mesh ${i} of the model has an index of ${past}, past its ${count} vertices.`,
      );
    }
    for (const texture of Object.values(material.textures)) {
      if (texture && !model.images[texture.image]) {
        throw new Error(`Mesh ${i} of the model reads image ${texture.image}, which it lacks.`);
      }
    }
  }
}

/** A part as its pool keeps it, whose fade a later level sets. */
type Writable = Omit<Part, 'fades'> & { fades: boolean };

/** The arrays of a mesh that its vertices and indices come from. */
const ARRAYS = [
  'positions',
  'normals',
  'uvs',
  'uvs1',
  'indices',
  'joints',
  'weights',
  'extra',
] as const;

const isShape = (item: Shape | ModelData<Extras>): item is Shape => 'vertexAt' in item;

/**
 * Creates shared vertex storage and an index buffer, with bounds, materials and textures per mesh.
 * One pipeline can draw any mesh. Each vertex uses 12 bytes for position and 8 for normal and UV
 * coordinates, 8 more when a mesh has a second uv set, 8 more when one has joints, and the size of
 * the extras' struct.
 *
 * @injects definition the vertices `vertexAt`, `positionAt` and `uv1At` read, the joints and
 * weights `influencesAt` reads, the boxes `boundsOf` reads, and the parts `partAt` and `partsOf`
 * read
 * @injects member the extras `pool.extra` reads
 * @binds 1 storage: `positionAt`, the positions
 * @binds 2 storage: `vertexAt`, the positions and the normals and uvs
 * @binds 1 storage: `uv1At`, the second uvs, when a mesh has them
 * @binds 1 storage: `influencesAt`, the joints and weights
 * @binds 1 storage: `boundsOf`, every mesh's box
 * @binds 1 storage: `pool.extra`, every vertex's extras
 * @binds 1 uniform: `partAt`, every part's material, and `partsOf`, every model's levels
 * @binds 1 uniform: `pool.texturesOf(index)` for `materials`, beside its textures and sampler, in
 * the fragment stage
 * @submits setup the first pipeline that reads the pool allocates its buffers and submits a compute
 * pass per shape. A model's images generate their mips as they decode
 * @owns 6 to 9 buffers, a uniform per way of reading textures, a pipeline per shape, textures,
 * samplers, bind groups, what `images` makes: positions, normals and uvs, indices, boxes, parts and
 * levels, then second uvs, joints and weights and extras when a mesh has them; each image decoded
 * once per format it is read in, and a group per set of a mesh's textures
 * @returns a pool you add shapes and models to and destroy
 */
export function create<E extends Extras = {}>(
  root: TgpuRoot,
  options: Options<E> = {},
): MeshPool<E> {
  const { room = { vertices: 0, indices: 0 } } = options;
  const extra: Extras = options.extra ?? {};
  const names = Object.keys(extra);
  const Extra = names.length > 0 ? d.struct(extra) : undefined;
  const stride = Extra ? d.sizeOf(d.arrayOf(Extra, 2)) / 2 : 0;
  const fields = names.map((name): Field => ({
    name,
    offset: d.memoryLayoutOf(Extra!, (vertex) => vertex[name]).offset / 4,
    components: layoutOf(extra[name]).components,
  }));
  const { queue } = root.device;
  const textures = createTextures(
    root,
    options.decode,
    Math.min(Math.max(Math.round(options.anisotropy ?? 1), 1), 16),
  );

  const meshList: Mesh[] = [];
  const groups: (() => TgpuBindGroup)[] = [];
  const models: Model[] = [];
  const parts: Part[] = [];
  const reaches: number[] = [];
  let vertices = 0;
  let indices = 0;
  let hasUvs1 = false;
  let hasJoints = false;

  // Use atomics to update bounds and plain words to read the same memory in shaders
  const extentData = root
    .createBuffer(d.arrayOf(d.atomic(d.u32), MOST * 6))
    .$usage('storage')
    .$name('boxes');
  const extentWords = root
    .createBuffer(d.arrayOf(d.u32, MOST * 6), root.unwrap(extentData))
    .$usage('storage');
  const partBuffer = root.createBuffer(d.arrayOf(PartData, MOST)).$usage('uniform').$name('parts');
  const levelBuffer = root.createBuffer(d.arrayOf(d.vec4u, MOST)).$usage('uniform').$name('levels');
  const partFloats = new Float32Array(MOST * PART_WORDS);
  const partWords = new Uint32Array(partFloats.buffer);
  const levelWords = new Uint32Array(MOST * LODS);

  const allocate = () => {
    const held = {
      vertices: vertices + room.vertices,
      indices: indices + room.indices,
      positions: root.createBuffer(d.arrayOf(d.f32, (vertices + room.vertices) * 3)),
      attributes: root.createBuffer(d.arrayOf(d.vec2u, vertices + room.vertices)),
      elements: root.createBuffer(d.arrayOf(d.u32, indices + room.indices)),
      uvs1: hasUvs1 ? root.createBuffer(d.arrayOf(d.vec2f, vertices + room.vertices)) : undefined,
      influences: hasJoints
        ? root.createBuffer(d.arrayOf(d.vec2u, vertices + room.vertices))
        : undefined,
      extras: Extra && root.createBuffer(d.arrayOf(Extra, vertices + room.vertices)),
    };
    return {
      ...held,
      positions: held.positions.$usage('storage').$name('positions'),
      attributes: held.attributes.$usage('storage').$name('attributes'),
      elements: held.elements.$usage('index', 'storage').$name('indices'),
      uvs1: held.uvs1?.$usage('storage').$name('uvs1'),
      influences: held.influences?.$usage('storage').$name('influences'),
      extras: held.extras?.$usage('storage').$name('extras'),
    };
  };
  type Held = ReturnType<typeof allocate>;

  /** What waits for the buffers: each mesh's upload or bake. */
  const waiting: ((into: Held) => void)[] = [];
  let made: Held | undefined;
  const held = () => {
    if (!made) {
      if (vertices + room.vertices === 0) {
        throw new Error(
          'A pipeline reads this mesh pool, which is empty. Add a model before you compile, or give the pool `room`.',
        );
      }
      made = allocate();
      for (const fill of waiting) fill(made);
      waiting.length = 0;
    }
    return made;
  };
  const whenHeld = (fill: (into: Held) => void) => {
    if (made) fill(made);
    else waiting.push(fill);
  };

  const upload = (
    mesh: Pick<Mesh, 'baseVertex' | 'firstIndex'>,
    data: Omit<MeshData<Extras>, 'material'>,
  ) =>
    whenHeld((into) => {
      const { baseVertex, firstIndex } = mesh;
      queue.writeBuffer(
        root.unwrap(into.positions),
        baseVertex * 12,
        data.positions as BufferSource,
      );
      queue.writeBuffer(root.unwrap(into.attributes), baseVertex * 8, pack(data.normals, data.uvs));
      queue.writeBuffer(root.unwrap(into.elements), firstIndex * 4, data.indices as BufferSource);
      if (into.uvs1 && data.uvs1) {
        queue.writeBuffer(root.unwrap(into.uvs1), baseVertex * 8, data.uvs1 as BufferSource);
      }
      if (into.influences && data.joints && data.weights) {
        const packed = packInfluences(data.joints, data.weights);
        queue.writeBuffer(root.unwrap(into.influences), baseVertex * 8, packed);
      }
      if (into.extras && names.some((name) => data.extra?.[name])) {
        queue.writeBuffer(
          root.unwrap(into.extras),
          baseVertex * stride,
          packExtras(data, fields, stride),
        );
      }
    });

  /** Writes the shape's vertices, indices and box in a compute pass of its own. */
  const bake = (mesh: Mesh, shape: Shape) =>
    whenHeld((into) => {
      const { baseVertex, firstIndex, vertexCount, indexCount } = mesh;
      const box = mesh.index * 6;
      const { vertexAt: vertexOf } = shape;
      const indexOf = meshes.isIndexed(shape) ? shape.indexAt : undefined;
      const points = into.positions.as('mutable');
      const looks = into.attributes.as('mutable');
      const elements = into.elements.as('mutable');
      const words = extentData.as('mutable');
      queue.writeBuffer(root.unwrap(extentData), mesh.index * BOX_BYTES, EMPTY_BOX);

      const kernel = tgpu.computeFn({
        workgroupSize: [WORKGROUP],
        in: { gid: d.builtin.globalInvocationId, lid: d.builtin.localInvocationIndex },
      })(({ gid, lid }) => {
        'use gpu';
        const i = gid.x;
        let point = boxes.identity();
        if (i < vertexCount) {
          const vertex = vertexOf(i);
          const at = (baseVertex + i) * 3;
          points.$[at] = vertex.position.x;
          points.$[at + 1] = vertex.position.y;
          points.$[at + 2] = vertex.position.z;
          const normal = std.pack2x16snorm(octEncode(std.normalize(vertex.normal)));
          looks.$[baseVertex + i] = d.vec2u(normal, std.pack2x16float(vertex.uv));
          point = boxes.schema({ low: vertex.position, high: vertex.position });
        }
        if (i < indexCount) {
          elements.$[firstIndex + i] = d.u32(indexOf === undefined ? i : indexOf(i));
        }

        const around = enclose(point, lid);
        if (lid < 3) {
          std.atomicMin(words.$[box + lid], ordered(around.low[lid]));
          std.atomicMax(words.$[box + 3 + lid], ordered(around.high[lid]));
        }
      });

      const encoder = root.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(root.createComputePipeline({ compute: kernel }).$name('bake'));
      pass.dispatchWorkgroups(Math.ceil(Math.max(vertexCount, indexCount) / WORKGROUP));
      pass.end();
      encoder.submit();
    });

  /** Gives a mesh its index and its ranges, those of `like` when it has the same arrays. */
  const take = (mesh: Omit<Mesh, 'index' | 'firstIndex' | 'baseVertex'>, like?: Mesh): Mesh => {
    if (meshList.length === MOST) throw new Error(`A mesh pool holds ${MOST} meshes at most.`);
    if (
      made &&
      !like &&
      (vertices + mesh.vertexCount > made.vertices || indices + mesh.indexCount > made.indices)
    ) {
      throw new Error(
        `A pipeline already reads this mesh pool, which has ${made.vertices - vertices} vertices and ${made.indices - indices} indices left, and the mesh needs ${mesh.vertexCount} and ${mesh.indexCount}. Add every model before you compile, or give the pool \`room\`.`,
      );
    }
    const { firstIndex, baseVertex } = like ?? { firstIndex: indices, baseVertex: vertices };
    const taken: Mesh = { ...mesh, index: meshList.length, firstIndex, baseVertex };
    meshList.push(taken);
    groups.push(() => textures.fallback);
    if (!like) {
      vertices += mesh.vertexCount;
      indices += mesh.indexCount;
    }
    return taken;
  };

  const writeParts = (first: number, count: number) =>
    queue.writeBuffer(
      root.unwrap(partBuffer),
      first * PART_WORDS * 4,
      partFloats,
      first * PART_WORDS,
      count * PART_WORDS,
    );

  /** Appends `drawn` as a level of `model`, seen from `from` on. */
  const append = (
    model: { index: number; parts: Writable[] },
    level: number,
    drawn: readonly Mesh[],
    from: number,
    fade: number,
  ) => {
    const first = parts.length;
    if (first + drawn.length > MOST) {
      throw new Error(`The models of a mesh pool draw ${MOST} parts at most, over every level.`);
    }
    for (const mesh of drawn) {
      const part: Writable = { index: parts.length, mesh, level, fades: fade > 0 };
      parts.push(part);
      model.parts.push(part);
      const { color, roughness, emission, metallic, opacity } = mesh.material;
      const at = part.index * PART_WORDS;
      partFloats.set([...color, roughness, ...emission, metallic, opacity], at);
      partWords[at + 9] = mesh.index;
      partFloats.set([from, NEVER, fade, 0, reaches[mesh.index] ?? 0], at + 10);
    }
    writeParts(first, drawn.length);
    levelWords[model.index * LODS + level] = first | (drawn.length << 16);
    queue.writeBuffer(root.unwrap(levelBuffer), 0, levelWords);
  };

  const modelOf = (drawn: readonly Mesh[], ready: Promise<void>): Model => {
    const model = { index: models.length, meshes: drawn, parts: [] as Writable[], ready };
    append(model, 0, drawn, 0, 0);
    models.push(model);
    return model;
  };

  const READY = Promise.resolve();

  const addShape = (shape: Shape, { surface, group }: AddOptions) => {
    if (shape.topology !== 'triangle-list') {
      throw new Error(`A mesh pool holds triangle lists, got ${shape.topology}.`);
    }
    const { vertexCount } = shape;
    const mesh = take({
      vertexCount,
      indexCount: meshes.isIndexed(shape) ? shape.indexCount : vertexCount,
      material: CHALK,
      skinned: false,
      doubleSided: false,
      masked: false,
      textured: false,
      ...(surface && { surface }),
    });
    if (group) groups[mesh.index] = () => group;
    bake(mesh, shape);
    return modelOf([mesh], READY);
  };

  const dropped = new Set<string>();
  /** What each mesh was added from, by its indices, as long as something else holds them. */
  const sources = new WeakMap<
    Uint32Array,
    { readonly from: MeshData<Extras>; readonly mesh: Mesh }
  >();

  const addModel = (data: ModelData<Extras>, { surface, group }: AddOptions) => {
    check(data);
    for (const each of made ? data.meshes : []) {
      const missing = (each.joints && !hasJoints && 'joints') || (each.uvs1 && !hasUvs1 && 'uvs1');
      if (missing) {
        throw new Error(
          `A pipeline already reads this mesh pool, which holds no ${missing}, and the model has them. Add a model with ${missing} before you compile, or drop them from this one.`,
        );
      }
    }
    const added = data.meshes.map((each) => {
      const known = sources.get(each.indices);
      const like = known && ARRAYS.every((key) => known.from[key] === each[key]) && known.mesh;
      const { color, roughness, metallic, emission, textures: slots, alpha } = each.material;
      const masked = alpha === 'mask';
      const mesh = take(
        {
          vertexCount: each.positions.length / 3,
          indexCount: each.indices.length,
          material: {
            color: [color[0], color[1], color[2]],
            roughness,
            metallic,
            emission: [...emission],
            opacity: color[3],
          },
          skinned: !!each.joints,
          doubleSided: each.material.doubleSided ?? false,
          masked,
          textured: masked || Object.values(slots).some(Boolean),
          ...(surface && { surface }),
        },
        like || undefined,
      );
      if (group) groups[mesh.index] = () => group;
      if (!made) {
        hasUvs1 ||= each.uvs1 !== undefined;
        hasJoints ||= each.joints !== undefined;
      }
      if (!like) {
        sources.set(each.indices, { from: each, mesh });
        upload(mesh, each);
      }
      queue.writeBuffer(root.unwrap(extentData), mesh.index * BOX_BYTES, boxOf(each.positions));
      reaches[mesh.index] = reachOf(each, data.skin);
      for (const [name, values] of Object.entries(each.extra ?? {})) {
        if (!values || name in extra || dropped.has(name)) continue;
        if (name === 'color' && allWhite(values)) continue;
        dropped.add(name);
        console.warn(
          `The mesh pool discards extra '${name}'. Create it with \`extra: { ${name}: ${typeFor(values, each.positions.length / 3)} }\` to keep the attribute.`,
        );
      }
      return mesh;
    });

    const uploading = data.meshes.map(async ({ material }, i) => {
      if (group || !added[i].textured) return;
      const { normalScale = 1, occlusionStrength = 1, alpha, alphaCutoff = 0.5 } = material;
      const read = textures.groupOf(material.textures, data.images, {
        normalScale,
        occlusionStrength,
        alphaCutoff: alpha === 'mask' ? alphaCutoff : 0,
      });
      const loaded = read instanceof Promise ? await read : read;
      groups[added[i].index] = () => loaded;
    });
    return modelOf(
      added,
      Promise.all(uploading).then(() => {}),
    );
  };

  // A pipeline reads these as it compiles, when the pool has every model
  const keepsUvs1 = tgpu.comptime((): boolean => held().uvs1 !== undefined);
  const inject: Inject = (cfg) =>
    cfg
      .with(positions, () => held().positions.as('readonly').$)
      .with(attributes, () => held().attributes.as('readonly').$)
      .with(secondUvs, () => held().uvs1!.as('readonly').$)
      .with(influences, () => {
        const bound = held().influences;
        if (!bound)
          throw new Error('The mesh pool has no model with joints for `skinned` to move.');
        return bound.as('readonly').$;
      })
      .with(extents, extentWords.as('readonly'))
      .with(partData, partBuffer.as('uniform'))
      .with(levelData, levelBuffer.as('uniform'))
      .with(keepsSecondSet, keepsUvs1);

  const extras = tgpu.accessor(
    d.arrayOf(Extra ?? d.struct({ none: d.u32 })),
    () => held().extras!.as('readonly').$,
  );
  const readerOf = (name: string) => {
    const reader = (i: number) => {
      'use gpu';
      return std.copy((extras.$[i] as Record<string, d.v4f>)[name]);
    };
    return reader;
  };

  const boxWords = extentData.as('mutable');
  const boxed = (index: number, low: d.v3f, high: d.v3f) => {
    'use gpu';
    for (const axis of tgpu.unroll([0, 1, 2])) {
      std.atomicStore(boxWords.$[index * 6 + axis], ordered(low[axis]));
      std.atomicStore(boxWords.$[index * 6 + 3 + axis], ordered(high[axis]));
    }
  };

  const destroy = () => {
    for (const buffer of [
      extentData,
      partBuffer,
      levelBuffer,
      made?.positions,
      made?.attributes,
      made?.elements,
      made?.uvs1,
      made?.influences,
      made?.extras,
    ]) {
      buffer?.destroy();
    }
    textures.destroy();
  };

  return {
    meshes: meshList,
    models,
    parts,

    get indices() {
      return held().elements;
    },

    add: (item, how = {}) => (isShape(item) ? addShape(item, how) : addModel(item, how)),

    group: (joined) =>
      modelOf(
        joined.flatMap((model) => model.meshes),
        Promise.all(joined.map((model) => model.ready)).then(() => {}),
      ),

    lod(model, coarse, { from, fade = 0 }) {
      const last = model.parts.at(-1)!.level;
      if (last + 1 === LODS) throw new Error(`A model has ${LODS} levels of detail at most.`);
      for (const part of model.parts as Writable[]) {
        const { index, level } = part;
        if (level !== last) continue;
        part.fades ||= fade > 0;
        partFloats[index * PART_WORDS + 11] = from;
        partFloats[index * PART_WORDS + 13] = fade;
        writeParts(index, 1);
      }
      append(model as Model & { parts: Writable[] }, last + 1, coarse.meshes, from, fade);
    },

    extra: Object.fromEntries(
      names.map((name) => [name, readerOf(name)]),
    ) as unknown as ExtraReaders<E>,

    inject: () => inject,

    texturesOf: (index) => groups[index](),
    enclose: boxed,

    destroy,
    [Symbol.dispose]: destroy,
  };
}
