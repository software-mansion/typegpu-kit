/**
 * This module stores instances of a mesh pool's models, one row each, and builds renderers that
 * draw them in colour, depth and shadow passes.
 *
 * @module
 * @injects definition its kind's table, which your kernels read and write
 * @binds 1 storage: a field of its kind's table, per half, as a table's getters bind
 * @binds 1 uniform: the pool's materials, in the vertex and fragment stages
 * @binds 1 uniform: a masked or textured mesh's texture settings, in the fragment stage
 * @binds 1 storage: a renderer's vertex stage, the live rows or a culling renderer's visible rows
 * @binds 2 storage, 1 uniform: a culling renderer's marking kernel, where `place`, `visible`,
 * `distance` and `bounds` run: the live rows, its scratch and the pool's materials
 * @requires indirect-first-instance option `cull: true` draws indirectly; without the feature it
 * draws every instance at its nearest level
 * @owns a table, a buffer, culling buffers, culling pipelines: the rows and the live ones by model;
 * and a culling renderer's 3 buffers and 2 kernels for each description it is added to, which own
 * its pipelines, colour, with a depth pipeline before it with `prepass`, or depth alone
 * @records what each description built of a renderer, in its pass. Before it, `record` uploads what
 * changed and dispatches a culling renderer's two kernels in a compute pass of their own, as
 * `prepare` does for a pass you open.
 */

import * as cameras from '../cameras.ts';
import * as passes from '../passes.ts';
import * as pipelines from '../pipelines.ts';
import * as table from '../table.ts';
import { type Props, type RowId, type TableDef } from '../table.ts';
import { type Inject } from '../inject.ts';
import { type Into } from '../passes.ts';
import type { meshes } from '../geometry/index.ts';
import {
  d,
  std,
  tgpu,
  type TgpuCommandEncoder,
  type TgpuRenderPipeline,
  type TgpuRoot,
} from 'typegpu';
import { encoderOf, type Frame } from '../frames.ts';
import { createCulling, ENTRY_BITS, ENTRY_MASK, RECORD, type Culling } from './culling.ts';
import { antialiased, colorAt, cutBelow, mappedNormal, masked, texturedBy } from './materials.ts';
import {
  boundsOf,
  partAt,
  partsOf,
  positionAt,
  uv1At,
  vertexAt,
  type Mesh,
  type MeshPool,
  type Model,
  type Part,
  type Surface,
} from './meshPool.ts';
import { Material, Point, shade, shadeClear } from './shading.ts';
import { Placement, skinned, skinnedPosition } from './skinning.ts';

// Pack each vec3f with a scalar to fill a 16-byte row in both layouts

/** The host row uses 80 bytes per instance. */
const placedHere = {
  position: d.vec3f,
  model: d.u32,
  /** Stores rotation as a unit quaternion. */
  rotation: d.vec4f,
  scale: d.vec3f,
  roughness: d.f32,
  color: d.vec3f,
  metallic: d.f32,
  emission: d.vec3f,
  opacity: d.f32,
};

/** The host row uses 48 bytes when kernels own the transform. */
const looks = {
  /** Holds the base colour in linear RGB, which textures multiply, or -1 for the mesh's own. */
  color: d.vec3f,
  /** Holds the roughness, from 0 for a mirror to 1, or -1 for the mesh's own. */
  roughness: d.f32,
  /** Holds the emitted light in linear RGB, or -1 for the mesh's own. */
  emission: d.vec3f,
  /** Holds the metalness, from 0 to 1, or -1 for the mesh's own. */
  metallic: d.f32,
  /** Holds the pool index of the model it shows. */
  model: d.u32,
  /** Holds how much it covers what lies behind it when blended, or -1 for the mesh's own. */
  opacity: d.f32,
};

/** The device transform uses 48 bytes per instance. */
const placement = {
  /** Holds the rotation as a unit quaternion. */
  rotation: d.vec4f,
  /** Holds the position in world space. */
  position: d.vec3f,
  /** Holds the scale factor per axis. */
  scale: d.vec3f,
};

/** What a row holds until something writes it: the mesh's own look. */
const OWN = {
  rotation: [0, 0, 0, 1],
  scale: [1, 1, 1],
  color: [-1, -1, -1],
  roughness: -1,
  emission: [-1, -1, -1],
  metallic: -1,
  opacity: -1,
} as const;

type Looks = typeof looks;
type Placed = typeof placement;
type Every = Placed & Looks;

/** This type selects whether the CPU or GPU kernels write positions, rotations and scales. */
export type Moved = 'host' | 'device';

type HostOf<H, M> = (M extends 'device' ? Looks : Placed & Looks) & H;
type DeviceOf<D, M> = (M extends 'device' ? Placed : {}) & D;

/** This type holds the transform, material and custom fields passed to a kind's hooks. */
export type InstanceOf<H, D, M> = d.InferGPU<d.WgslStruct<HostOf<H, M> & DeviceOf<D, M>>>;

/** This type describes a vertex decoded by `meshPool.vertexAt`. */
export type Vertex = d.InferGPU<typeof meshes.Vertex>;

export { Placement } from './skinning.ts';

/** This schema describes a world-space sphere for testing instance visibility. */
export const Sphere = d.struct({ center: d.vec3f, radius: d.f32 });
export type Sphere = d.InferGPU<typeof Sphere>;

/** This schema describes the surface at a pixel: a point, which can lie off the mesh, and a material. */
export const Shaded = d.struct({ point: Point, material: Material });
export type Shaded = d.InferGPU<typeof Shaded>;

/** @hidden A surface with its coverage, which an impostor works out from the same samples. */
export const Covered = d.struct({ point: Point, material: Material, coverage: d.f32 });

/** This type describes a pixel of an instance, as `coverage`, `material` and `surface` read it. */
export interface Pixel<I> {
  /** Holds the point on the mesh. */
  readonly point: Point;
  /** Holds the transform, material and custom fields of the instance. */
  readonly instance: I;
  /** Holds the pool index of the mesh, as in `model.meshes[0].index`. */
  readonly mesh: number;
  /** Holds the values interpolated from `carry`, which impostors don't run, or zero without it. */
  readonly carried: d.v4f;
}

type Reserved = 'host' | 'device' | 'row' | 'alive' | 'span' | 'slotOf';

type Base = { readonly [K in keyof Placed | keyof Looks]?: 'is a field of every instance' } & {
  readonly [K in Reserved]?: 'is reserved by table.define';
};

/** The functions of a kind that shaders call with an instance. Every one is optional. */
export interface Hooks<I> {
  /**
   * Returns the instance transform from custom data, such as a simulation buffer. All passes use
   * it, including culling and the distance that picks a level of detail. It runs for each vertex in
   * every pass; when it does heavy work, a kernel that writes device rows once a frame costs less.
   * Default the instance `position`, `rotation` and `scale`.
   * @gpu
   */
  readonly place?: (instance: I) => Placement;
  /**
   * Controls visibility in every renderer and pass, including shadows, without removing the
   * instance. Culling renderers omit hidden instances from their lists. Other renderers collapse
   * their triangles. Default always.
   * @gpu
   */
  readonly visible?: (instance: I) => boolean;
  /**
   * Selects the pose that moves the vertices by their joints. Return an id from the `poses.create`
   * piped into the renderer. Culling uses the mesh bounds in the bind pose, so supply `bounds` if
   * animation extends beyond them. Meshes must have joints. Default none, the bind pose.
   * @gpu
   */
  readonly pose?: (instance: I) => number;
  /**
   * Moves a vertex in object space, after its pose and before the instance transform, in every
   * pass. Normals remain as the mesh or pose supplies them. Default the mesh or posed position.
   * @gpu
   */
  readonly deform?: (vertex: Vertex, instance: I) => d.v3f;
  /**
   * Returns the world-space sphere for culling. `base` surrounds the model's box after the instance
   * transform. A kind with `deform` must provide this function to support culling. Default
   * `base`.
   * @gpu
   */
  readonly bounds?: (instance: I, base: Sphere) => Sphere;
  /**
   * Returns the distance that picks the model's level of detail, such as 0 to keep an instance at
   * its nearest. `metres` is how far it stands from the eye. Default `metres`.
   * @gpu
   */
  readonly distance?: (instance: I, metres: number) => number;
  /** Selects the phase an impostor of the model shows, from 0. Default 0. @gpu */
  readonly phase?: (instance: I) => number;
  /**
   * Returns four values to interpolate between vertices and hand to the fragment hooks as
   * `pixel.carried`. For example, read an extra attribute with `pool.extra.tint(vertexIndex)`.
   * `vertexIndex` indexes the pool, as in `meshPool.vertexAt`. Impostors don't call it. Default
   * none, which omits four floats per vertex and sets `carried` to zero.
   * @gpu
   */
  readonly carry?: (vertexIndex: number, instance: I) => d.v4f;
  /**
   * Returns the material at a pixel. `base` combines the look of the instance and its mesh with the
   * mesh textures, as `materials.textured` does, or what an impostor captured. Default `base`.
   * @gpu
   */
  readonly material?: (pixel: Pixel<I>, base: Material) => Material;
  /**
   * Replaces the mesh surface at each pixel. `pixel.point` is the point on the mesh and `base` its
   * material. The colour pass shades the returned point at the mesh depth. The shadow pass writes
   * the returned point's depth, so shadows follow the shaded surface. Mesh masks apply in both
   * passes. A kind can supply either `material` or `surface`. Default the mesh surface.
   * @gpu
   */
  readonly surface?: (pixel: Pixel<I>, base: Material) => Shaded;
  /**
   * Returns how much of the pixel the instance covers, from 0 to 1, to cut holes in its shape,
   * such as lace. It runs before `material` or `surface`, in every pass, shadows included. With
   * multisampling, coverage selects a share of samples; otherwise, pixels below one half are
   * discarded. Blended renderers scale opacity by it. Default none: the instance covers every
   * pixel it rasterises, and opaque renderers keep early depth testing.
   * @gpu
   */
  readonly coverage?: (pixel: Pixel<I>) => number;
}

export interface KindOptions<H extends Props, D extends Props, M extends Moved> extends Hooks<
  InstanceOf<H, D, M>
> {
  /** Adds fields written on the CPU, as in `table.define`. Default none. */
  readonly host?: H & Base;
  /** Adds fields written by GPU kernels. Default none. */
  readonly device?: D & Base;
  /**
   * Stores position, rotation and scale in device fields when set to `'device'`, so kernels can
   * write them. Default `'host'`.
   */
  readonly transform?: M;
}

/** @hidden The hooks of a mesh that draws a `Surface`, which works out its coverage as well. */
export interface CardHooks<I> extends Hooks<I> {
  readonly '~covered'?: (pixel: Pixel<I>, base: Material) => d.Infer<typeof Covered>;
}

/** @hidden Builds a surface's hooks over a kind's placement and phase. */
export type SurfaceHooks = <I>(
  placementOf: (instance: I) => Placement,
  phaseOf: (instance: I) => number,
) => CardHooks<I>;

type Shaders = ReturnType<typeof shadersOf>;

/** This type combines an instance table definition with its hooks. It needs no root. */
export type Kind<
  N extends string = string,
  H extends Props = {},
  D extends Props = {},
  M extends Moved = Moved,
> = TableDef<N, HostOf<H, M>, DeviceOf<D, M>> & {
  readonly '~kind': {
    /** Builds the shaders of a mesh, with the hooks of its surface in place of the kind's. */
    readonly shadersFor: (surface?: Surface) => Shaders;
    /** Indicates whether `deform` can move vertices beyond the mesh boxes without `bounds`. */
    readonly unbounded: boolean;
    readonly posed: boolean;
    readonly moved: M;
    /** Describes custom fields for type checking only. */
    readonly own?: d.InferInput<d.WgslStruct<H & D>>;
  };
};

// oxlint-disable-next-line typescript/no-explicit-any -- matches a kind of any fields
export type AnyKind = Kind<string, any, any, Moved>;

type Plain = Kind<'Instance', {}, {}, 'host'>;

/**
 * This id identifies an instance and carries its kind, as in `Id<typeof Fish>`. Plain sets use
 * `Id`. Removing the instance makes its id stale.
 */
export type Id<K extends AnyKind = Plain> = RowId<K>;

type OwnOf<K extends AnyKind> = NonNullable<K['~kind']['own']>;

/**
 * These values set the transform, look and custom fields in `add` and `write`. All are optional.
 * Vectors also take any array of numbers, such as a `Float32Array` from a math library. You can
 * spread in a value from `materials`. Omitted fields keep their values. A new instance has the
 * identity transform and shows each mesh's own material, white chalk for shapes. A look you give
 * replaces that of every mesh of the model, and mesh textures multiply it.
 */
export type Values<K extends AnyKind = Plain> = {
  readonly position?: table.FieldInput<d.Vec3f>;
  /** Sets rotation as a unit quaternion `[x, y, z, w]`. */
  readonly rotation?: table.FieldInput<d.Vec4f>;
  /** Sets one scale factor for all axes or a separate factor per axis. */
  readonly scale?: number | table.FieldInput<d.Vec3f>;
  readonly color?: table.FieldInput<d.Vec3f>;
  readonly roughness?: number;
  readonly metallic?: number;
  readonly emission?: table.FieldInput<d.Vec3f>;
  /**
   * Sets how much the instance covers objects behind it when the renderer uses `blend:
   * 'translucent'` or `'clear'`.
   */
  readonly opacity?: number;
} & ([keyof OwnOf<K>] extends [never] ? unknown : Partial<OwnOf<K>>);

export interface Options<K extends AnyKind = Plain, H extends boolean = boolean> {
  /** Selects a kind from `instances.define`. Default one with a transform and a look. */
  readonly kind?: K;
  /** Limits the number of instances. An instance takes one row, however many meshes it shows. */
  readonly capacity: number;
  /**
   * Sets values for fields that `add` omits. Default none: the identity transform, each mesh's
   * material and zero for custom fields.
   */
  readonly defaults?: Values<K>;
  /**
   * Keeps last frame's rows, as a table's `history` does, so motion follows every instance that
   * moves, whether the CPU or a kernel moves it. `flush` then takes the frame. Default false.
   */
  readonly history?: H;
}

/** This schema holds a mesh corner position and the values interpolated across pixels. */
export const Corner = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  normal: d.vec3f,
  uv: d.vec2f,
  uv1: d.vec2f,
  row: d.u32,
  /** Holds the pool's part, which `meshPool.partAt` reads. */
  part: d.u32,
});
export type Corner = d.Infer<typeof Corner>;

const Carrying = d.struct({ ...Corner.propTypes, carried: d.vec4f });
type Carrying = d.Infer<typeof Carrying>;

/** This schema holds the shaded pixel colour. Blended renderers use premultiplied colour. */
export const Lit = d.struct({ color: d.vec4f });
export type Lit = d.Infer<typeof Lit>;

const Cast = d.struct({ position: d.vec4f });

export interface RendererOptions {
  /**
   * Selects how the renderer combines with what is behind it. `'translucent'` blends the shaded
   * colour by the instance `opacity`. `'clear'` blends only reflected light by it, as glass does,
   * and keeps highlights whole. Both test depth without writing it, so draw them after opaque
   * drawings. Default `'opaque'`.
   */
  readonly blend?: 'opaque' | 'translucent' | 'clear';
  /**
   * Replaces the lighting hooks of the description's `lighting` for this renderer.
   * Default `shading.shade`.
   * @gpu
   */
  readonly shade?: (material: Material, point: Point) => d.v3f;
  /**
   * Draws only what each description's camera sees, and each model's level of detail for its
   * distance. Without it, a renderer draws every instance at its nearest level. Default false.
   */
  readonly cull?: boolean;
  /**
   * Sets the view levels of detail measure distance from. Default the description's camera. A
   * shadow's camera is the light's, so without this shadows draw every instance at its nearest
   * level.
   */
  readonly eye?: cameras.View;
  /** Draws coarser levels in the distance, as `pool.lod` sets them, with `cull`. Default true. */
  readonly lods?: boolean;
  /**
   * Draws depth before colour, so each pixel shades once where instances overlap, such as cards or
   * masked leaves. Opaque renderers only. Default false.
   */
  readonly prepass?: boolean;
}

/** Draws a set of instances. Add it to a description for each pass that shows them. */
export interface Renderer extends passes.Compound<Lit, Corner> {
  /** Returns the renderer with `fill` after its own fills, such as `poses.inject()`. */
  pipe(fill: Inject): Renderer;
}

/** A table of instances, whose rows each show one model of the pool. */
export interface Instances<K extends AnyKind = AnyKind, H extends boolean = false> extends Omit<
  table.Table<K>,
  'add' | 'write' | 'flush' | 'fields'
> {
  /** Gives the kind of its rows. */
  readonly kind: K;
  /** Adds an instance of `model` and returns its id. Throws when the set is full. */
  add(model: Model, values?: Values<K>): Id<K>;
  write(id: Id<K>, values: Values<K>): void;
  /** Provides one handle per field, as a table's `fields` does, except the model `add` sets. */
  readonly fields: Omit<table.Fields<K>, 'model'>;
  /**
   * Uploads what changed since the last flush. A pass that draws the set does it as it records, so
   * call it yourself only before a kernel reads the rows.
   */
  readonly flush: true extends H
    ? (target: Frame | TgpuCommandEncoder) => void
    : (target?: Frame | TgpuCommandEncoder) => void;
  /** Creates a renderer, which every pass that shows the instances can share. */
  renderer(options?: RendererOptions): Renderer;
}

const rowOf = tgpu.slot<(entry: number) => number>();
const blended = tgpu.slot(false);
const clearing = tgpu.slot(false);
const texturing = tgpu.slot(false);
const shading = /* @__PURE__ */ tgpu.slot<(material: Material, point: Point) => d.v3f>(shade);
const twoSided = tgpu.slot(false);
const cutting = tgpu.slot(false);
const covering = tgpu.slot(false);
const prepassed = tgpu.slot(false);
/** How a part in a crossfade gives up pixels: its samples through the mask, or whole pixels. */
const fading = tgpu.slot<'none' | 'samples' | 'pixels'>('none');
/** Whether a renderer picks levels of detail by distance rather than always the nearest. */
const levelled = tgpu.slot(false);
const eye = tgpu.accessor(d.vec3f);

/** Orders a 4×4 block of pixels so a rising share of them fades evenly. */
const thresholdAt = (pixel: d.v2f) => {
  'use gpu';
  const x = d.u32(pixel.x) & 3;
  const y = d.u32(pixel.y) & 3;
  const a = x ^ y;
  const index = ((a & 1) << 3) | ((y & 1) << 2) | (a & 2) | ((y >>> 1) & 1);
  return (d.f32(index) + 0.5) / 16;
};

/** Sets bits of `kept` for the share of samples that `coverage` covers. */
const coveredSamples = (kept: number, coverage: number) => {
  'use gpu';
  const count = d.u32(passes.sampleCount.$);
  const total = d.f32(std.countOneBits(kept & ((d.u32(1) << count) - 1)));
  let covered = d.u32(0);
  let seen = d.f32(0);
  for (let sample = d.u32(0); sample < count; sample++) {
    const bit = d.u32(1) << sample;
    if ((kept & bit) !== 0) {
      if (coverage * total > seen + 0.5) covered = covered | bit;
      seen += 1;
    }
  }
  return covered;
};

/** Turns coverage into what a pixel writes, and discards a pixel it leaves empty. */
const shareOf = (raw: number) => {
  'use gpu';
  let coverage = d.f32(raw);
  if (blended.$) return coverage;
  if (covering.$) {
    // Sharpen coverage to one pixel before alpha-to-coverage to avoid a dithered band on
    // magnified atlases
    const across = std.max(std.fwidth(coverage), 1e-4);
    coverage = std.saturate((coverage - 0.5) / across + 0.5);
    if (coverage <= 0) std.discard();
  } else {
    if (coverage < 0.5) std.discard();
    coverage = 1;
  }
  return coverage;
};

const pointOf = (corner: Corner) => {
  'use gpu';
  const world = corner.world;
  const view = cameras.towards(cameras.current.$, world);
  let bent = std.normalize(corner.normal);
  // Light back faces from their visible side
  if (twoSided.$) {
    if (std.dot(bent, view) < 0) bent = bent * -1;
  }
  if (texturing.$) bent = mappedNormal(bent, world, corner.uv, corner.uv1);
  return Point({ position: world, normal: bent, view, uv: corner.uv, uv1: corner.uv1 });
};

const depthOf = (position: d.v3f) => {
  'use gpu';
  const clip = cameras.toClip(position);
  return std.saturate(clip.z / clip.w);
};

/** Rotates `v` by unit quaternion `q`. Use `d.vec4f(-q.xyz, q.w)` to undo the rotation. */
export const rotate = (q: d.v4f, v: d.v3f) => {
  'use gpu';
  const twice = std.cross(q.xyz, v) * 2;
  return v + twice * q.w + std.cross(q.xyz, twice);
};

/**
 * Returns the rotation that turns a model facing +z towards `direction` and keeps it upright, for a
 * kernel or a kind's `place`.
 */
export const toward = (direction: d.v3f) => {
  'use gpu';
  const forward = std.normalize(direction);
  const yaw = std.atan2(forward.x, forward.z) * 0.5;
  const pitch = std.asin(std.clamp(forward.y, -1, 1)) * -0.5;
  const cy = std.cos(yaw);
  const sy = std.sin(yaw);
  const cp = std.cos(pitch);
  const sp = std.sin(pitch);

  return d.vec4f(cy * sp, sy * cp, -sy * sp, cy * cp);
};

const placed = (where: Placement, local: d.v3f) => {
  'use gpu';
  return rotate(where.rotation, local * where.scale) + where.position;
};

/** Hidden instances collapse beyond the far plane so they produce no fragments. */
const HIDDEN = d.vec4f(0, 0, 2, 1);

type ShaderRow<I> = { readonly [K in keyof Every]: (slot: number) => d.InferGPU<Every[K]> } & {
  readonly row: (slot: number) => I;
};

function shadersOf<I>(Row: ShaderRow<I>, PixelOf: d.WgslStruct, hooks: CardHooks<I>) {
  const { place, visible, pose, deform, bounds, distance, carry } = hooks;
  const { material, surface, coverage: share, '~covered': coveredSurface } = hooks;
  const cuts = share !== undefined;

  const placementOf = (row: number) => {
    'use gpu';
    if (place !== undefined) return Placement(place(Row.row(row)));
    return Placement({
      rotation: Row.rotation(row),
      position: Row.position(row),
      scale: Row.scale(row),
    });
  };

  const clipOf = (world: d.v3f, row: number) => {
    'use gpu';
    if (visible !== undefined && !visible(Row.row(row))) return d.vec4f(HIDDEN);
    return cameras.toClip(world);
  };

  const at = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    const row = rowOf.$(instanceIndex);
    const part = instanceIndex >>> ENTRY_BITS;
    const where = placementOf(row);
    let local = vertexAt(vertexIndex);
    if (pose !== undefined) local = skinned(vertexIndex, local, pose(Row.row(row)));
    let shaped = d.vec3f(local.position);
    if (deform !== undefined) shaped = deform(local, Row.row(row));
    const world = placed(where, shaped);
    const position = clipOf(world, row);
    const normal = rotate(where.rotation, local.normal / where.scale);
    const uv1 = uv1At(vertexIndex);
    if (carry !== undefined) {
      const carried = carry(vertexIndex, Row.row(row));
      return Carrying({ position, world, normal, uv: local.uv, uv1, row, part, carried });
    }
    return Corner({ position, world, normal, uv: local.uv, uv1, row, part });
  };

  /** Reads positions alone, for a depth-only pass whose pixels need nothing else. */
  const cast = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    const row = rowOf.$(instanceIndex);
    let local = d.vec3f();
    if (deform !== undefined) {
      let vertex = vertexAt(vertexIndex);
      if (pose !== undefined) vertex = skinned(vertexIndex, vertex, pose(Row.row(row)));
      local = deform(vertex, Row.row(row));
    } else {
      local = positionAt(vertexIndex);
      if (pose !== undefined) local = skinnedPosition(vertexIndex, local, pose(Row.row(row)));
    }
    return Cast({ position: clipOf(placed(placementOf(row), local), row) });
  };

  const opacityOf = (corner: Corner) => {
    'use gpu';
    const given = Row.opacity(corner.row);
    return std.select(given, partAt(corner.part).opacity, given < 0);
  };

  const pixelOf = (corner: Corner, point: Point) => {
    'use gpu';
    let carried = d.vec4f();
    if (carry !== undefined) carried = d.vec4f((corner as Carrying).carried);
    const instance = Row.row(corner.row);
    const mesh = partAt(corner.part).mesh;
    return PixelOf({ point, instance, mesh, carried }) as unknown as Pixel<I>;
  };

  /** The look of the instance, or of its mesh where the instance leaves it, with textures. */
  const standard = (corner: Corner, point: Point, sampled: d.v4f) => {
    'use gpu';
    const row = corner.row;
    const own = partAt(corner.part);
    const color = Row.color(row);
    const roughness = Row.roughness(row);
    const emission = Row.emission(row);
    const metallic = Row.metallic(row);
    const factors = Material({
      color: std.select(color, own.color, color.x < 0),
      roughness: std.select(roughness, own.roughness, roughness < 0),
      emission: std.select(emission, own.emission, emission.x < 0),
      metallic: std.select(metallic, own.metallic, metallic < 0),
      occlusion: 1,
    });
    if (texturing.$) return texturedBy(factors, point, sampled);
    return factors;
  };

  const coverageOf = (corner: Corner, point: Point) => {
    'use gpu';
    if (share !== undefined) return d.f32(share(pixelOf(corner, point)));
    return d.f32(1);
  };

  const distanceOf = (row: number) => {
    'use gpu';
    const metres = std.distance(eye.$, placementOf(row).position);
    if (distance !== undefined) return d.f32(distance(Row.row(row), metres));
    return metres;
  };

  /** The thresholds a part keeps in its crossfades, from `x` up to but not including `y`. */
  const keptRange = (corner: Corner) => {
    'use gpu';
    const part = partAt(corner.part);
    const metres = distanceOf(corner.row);
    let range = d.vec2f(0, 1);
    if (part.fadeFar > 0) {
      range.y = std.saturate((part.far + part.fadeFar / 2 - metres) / part.fadeFar);
    }
    if (part.fadeNear > 0) {
      range.x = std.saturate((part.near - part.fadeNear / 2 - metres) / part.fadeNear + 1);
    }
    return range;
  };

  /** Discards a pixel another level draws. */
  const handOver = (corner: Corner) => {
    'use gpu';
    if (fading.$ === 'pixels') {
      const range = keptRange(corner);
      const threshold = thresholdAt(corner.position.xy);
      if (threshold < range.x || threshold >= range.y) std.discard();
    }
  };

  /** The samples an opaque pixel writes in a crossfade, with its coverage folded in. */
  const kept = (corner: Corner, shown: Lit) => {
    'use gpu';
    const range = keptRange(corner);
    const count = d.u32(passes.sampleCount.$);
    let samples = d.u32(0);
    for (let sample = d.u32(0); sample < count; sample++) {
      const threshold = (d.f32(sample) + 0.5) / d.f32(count);
      if (threshold >= range.x && threshold < range.y) samples = samples | (d.u32(1) << sample);
    }
    if (cuts && !blended.$) samples = coveredSamples(samples, shown.color.w);
    return samples;
  };

  /** The surface a pixel shows, whose mask discards it, and its coverage where that is free. */
  const surfaceAt = (corner: Corner, point: Point) => {
    'use gpu';
    let sampled = d.vec4f(1);
    if (texturing.$ || cutting.$) sampled = colorAt(corner.uv, corner.uv1);
    if (cutting.$) {
      if (cutBelow(sampled.a, opacityOf(corner))) std.discard();
    }
    const base = standard(corner, point, sampled);
    if (coveredSurface !== undefined) {
      const pixel = pixelOf(corner, point);
      const here = coveredSurface(pixel, base);
      let made = Material(here.material);
      if (material !== undefined) made = material(pixel, made);
      return Covered({ point: here.point, material: made, coverage: here.coverage });
    }
    if (surface !== undefined) {
      const here = surface(pixelOf(corner, point), base);
      return Covered({ point: here.point, material: here.material, coverage: 1 });
    }
    if (material !== undefined) {
      const made = material(pixelOf(corner, point), base);
      return Covered({ point, material: made, coverage: 1 });
    }
    return Covered({ point, material: base, coverage: 1 });
  };

  const lit = (corner: Corner) => {
    'use gpu';
    const point = pointOf(corner);
    // Discard by coverage before the surface, so pixels a card leaves empty skip its work
    let coverage = d.f32(1);
    if (cuts && !prepassed.$) coverage = shareOf(coverageOf(corner, point));
    handOver(corner);
    const here = surfaceAt(corner, point);
    const made = antialiased(here.material, here.point.normal);
    if (clearing.$) {
      return Lit({ color: shadeClear(made, here.point, opacityOf(corner)) * coverage });
    }
    const color = shading.$(made, here.point);
    if (blended.$) {
      const opacity = opacityOf(corner) * coverage;
      return Lit({ color: d.vec4f(color * opacity, opacity) });
    }
    return Lit({ color: d.vec4f(color, coverage) });
  };

  /** What a prepass writes: the coverage alone. */
  const covered = (corner: Corner) => {
    'use gpu';
    let coverage = d.f32(1);
    if (cuts) coverage = shareOf(coverageOf(corner, pointOf(corner)));
    handOver(corner);
    if (cutting.$) {
      if (masked(corner.uv, corner.uv1, opacityOf(corner))) std.discard();
    }
    return Lit({ color: d.vec4f(0, 0, 0, coverage) });
  };

  /** Tells a depth-only pass of a mesh what its mask or `coverage` cut away. */
  const cutAway = (corner: Corner) => {
    'use gpu';
    // Take the coverage first, so its derivatives run for every pixel
    let coverage = d.f32(1);
    if (cuts) coverage = coverageOf(corner, pointOf(corner));
    let away = coverage < 0.5;
    if (cutting.$) away = away || masked(corner.uv, corner.uv1, opacityOf(corner));
    return away;
  };

  /** Gives a depth-only pass the point a surface shows. */
  const placing = (corner: Corner) => {
    'use gpu';
    const point = pointOf(corner);
    if (cuts && coveredSurface === undefined) {
      if (coverageOf(corner, point) < 0.5) std.discard();
    }
    const here = surfaceAt(corner, point);
    if (coveredSurface !== undefined && here.coverage < 0.5) std.discard();
    return d.vec3f(here.point.position);
  };

  const seen = (row: number, level: number) => {
    'use gpu';
    if (visible !== undefined && !visible(Row.row(row))) return false;
    const model = Row.model(row);
    const drawn = partsOf(model, level);
    if (drawn.y === 0) return false;
    if (levelled.$) {
      const part = partAt(drawn.x);
      const fades = std.select(d.f32(0.5), d.f32(0), passes.depthOnly.$);
      const metres = distanceOf(row);
      if (metres < part.near - part.fadeNear * fades) return false;
      if (metres >= part.far + part.fadeFar * fades) return false;
    }

    const own = partsOf(model, 0);
    let low = d.vec3f(3.4e38);
    let high = d.vec3f(-3.4e38);
    for (let i = own.x; i < own.x + own.y; i++) {
      const box = boundsOf(partAt(i).mesh);
      low = std.min(low, box.center - box.half);
      high = std.max(high, box.center + box.half);
    }
    const where = placementOf(row);
    let sphere = Sphere({
      center: placed(where, (low + high) * 0.5),
      radius: std.length((high - low) * 0.5 * where.scale),
    });
    if (bounds !== undefined) sphere = Sphere(bounds(Row.row(row), sphere));
    return cameras.sees(cameras.current.$, sphere.center, sphere.radius);
  };

  return {
    Vertex: carry ? (Carrying as unknown as typeof Corner) : Corner,
    at,
    cast,
    lit,
    covered,
    kept,
    cutAway,
    cuts,
    placing,
    /** Indicates whether a surface replaces the mesh's, so depth-only passes write its depth. */
    surfaced: surface !== undefined || coveredSurface !== undefined,
    seen,
  };
}

const BASE = new Set([...Object.keys(placement), ...Object.keys(looks)]);

/**
 * Defines an instance kind with custom fields, transform ownership and hooks for vertex motion or
 * materials. `name` brands set ids, as in `Id<typeof Fish>`, and labels the table and WGSL. Throws
 * if both `material` and `surface` are supplied, or a custom field duplicates a built-in one.
 *
 * @param name a label for ids and WGSL
 * @returns a kind to give `instances.create` as `kind`
 */
export function define<
  const N extends string,
  H extends Props = {},
  D extends Props = {},
  M extends Moved = 'host',
>(name: N, options: KindOptions<H, D, M> = {}): Kind<N, H, D, M> {
  type I = InstanceOf<H, D, M>;
  const { host = {}, device = {}, transform = 'host' as M, ...hooks } = options;
  if (hooks.material && hooks.surface)
    throw new Error(`The kind '${name}' must supply either material or surface, not both.`);
  for (const key of [...Object.keys(host), ...Object.keys(device)]) {
    if (BASE.has(key))
      throw new Error(`'${key}' is a built-in instance field. Choose another name.`);
  }

  // Either placement has the same fields as the hooks, with the transform in the chosen part.
  // TypeScript cannot narrow the generic transform with the runtime branch.
  const Row = (transform === 'device'
    ? table.define(name, { host: { ...looks, ...host }, device: { ...placement, ...device } })
    : table.define(name, { host: { ...placedHere, ...host }, device })) as unknown as TableDef<
    N,
    HostOf<H, M>,
    DeviceOf<D, M>
  > &
    ShaderRow<I>;

  const PixelOf = d
    .struct({ point: Point, instance: Row['~parts'].row, mesh: d.u32, carried: d.vec4f })
    .$name(`${name}Pixel`);
  const { place, phase } = hooks;
  const placementOf = (instance: I) => {
    'use gpu';
    if (place !== undefined) return Placement(place(instance));
    const own = instance as Placement;
    return Placement({ rotation: own.rotation, position: own.position, scale: own.scale });
  };
  const phaseOf = (instance: I) => {
    'use gpu';
    if (phase !== undefined) return d.u32(phase(instance));
    return d.u32(0);
  };

  const made = new Map<Surface | undefined, Shaders>();
  const shadersFor = (surface?: Surface) => {
    let shaders = made.get(surface);
    if (!shaders) {
      const card = surface && (surface['~hooks'] as SurfaceHooks)<I>(placementOf, phaseOf);
      const { pose: _pose, carry: _carry, surface: _surface, ...shared } = hooks;
      shaders = shadersOf<I>(Row, PixelOf, card ? { ...shared, ...card } : hooks);
      made.set(surface, shaders);
    }
    return shaders;
  };

  return Object.assign(Row, {
    '~kind': {
      shadersFor,
      unbounded: hooks.deform !== undefined && hooks.bounds === undefined,
      posed: hooks.pose !== undefined,
      moved: transform,
    },
  });
}

/** The kind of a set created without one, with a transform and a look. */
export const Instance: Plain = /* @__PURE__ */ define('Instance');

/** A kind whose `pose` field holds the pose that moves each instance, as `poses.add` returns it. */
export const Posed = /* @__PURE__ */ define('Posed', {
  host: { pose: d.u32 },
  pose: (instance) => {
    'use gpu';
    return instance.pose;
  },
});

/** What a mesh needs of its pipeline, which meshes of the same look share. */
interface Look {
  readonly surface: Surface | undefined;
  readonly doubleSided: boolean;
  readonly masked: boolean;
  readonly textured: boolean;
  readonly fades: boolean;
}

/**
 * Creates a set of instances with transforms, looks and optional custom fields. Each instance
 * shows one model of the pool, whatever its number of meshes.
 *
 * @param pool the mesh pool whose models it draws
 * @returns a set of instances you destroy
 */
export function create<K extends AnyKind = Plain, const H extends boolean = false>(
  root: TgpuRoot,
  pool: MeshPool,
  options: Options<K, H>,
): Instances<K, H> {
  const kind = (options.kind ?? Instance) as K;
  const { name } = kind['~parts'];
  const { shadersFor, unbounded, posed } = kind['~kind'];
  const { capacity, history = false } = options;

  const rowValues = (given: Values): table.Values<K> => {
    const { scale } = given;
    const values = typeof scale === 'number' ? { ...given, scale: [scale, scale, scale] } : given;
    return values as table.Values<K>;
  };
  const rows = table.create(root, kind, {
    capacity,
    history: history as boolean,
    defaults: rowValues({ ...OWN, ...options.defaults }),
  });

  // The live slots by model after their count, so a part's instances start where its model's do
  const listing = root
    .createBuffer(d.arrayOf(d.u32, capacity + 1))
    .$usage('storage')
    .$name(`${name}_listing`);
  const listed = listing.as('readonly');
  const packed = new Uint32Array(capacity + 1);
  const runs: { readonly model: Model; readonly slots: number[]; first: number }[] = [];
  const runOf: ((typeof runs)[number] | undefined)[] = [];
  const modelAt = new Uint16Array(capacity);
  const orderAt = new Uint32Array(capacity);
  let changed = false;
  const cullings: Culling[] = [];

  const flush = (target?: Frame | TgpuCommandEncoder) => {
    rows.flush(target);
    if (!changed) return;
    changed = false;
    let next = 1;
    for (const run of runs) {
      run.first = next;
      packed.set(run.slots, next);
      next += run.slots.length;
    }
    packed[0] = next - 1;
    root.device.queue.writeBuffer(root.unwrap(listing), 0, packed, 0, next);
  };

  const unlist = (slot: number) => {
    const { slots } = runOf[modelAt[slot]]!;
    const last = slots.pop()!;
    if (last !== slot) {
      slots[orderAt[slot]] = last;
      orderAt[last] = orderAt[slot];
    }
    changed = true;
  };

  const source = root.pipe(pool.inject()).pipe(rows.inject());

  const looksOf = (look: Look, what?: string) => ({
    label: [
      name,
      what,
      look.surface && 'card',
      look.doubleSided && 'two-sided',
      look.masked && 'masked',
    ]
      .filter(Boolean)
      .join(' '),
    primitive: { cullMode: look.doubleSided ? 'none' : 'back' } as const,
  });

  const make = (settings: RendererOptions, fills: Inject): Renderer => {
    const { blend = 'opaque', eye: viewer, prepass = false, lods = true } = settings;
    const translucent = blend !== 'opaque';
    if (settings.cull && unbounded) {
      throw new Error(`The kind '${name}' uses deform. Supply bounds before enabling culling.`);
    }
    // Without the feature an indirect draw past the first instance draws nothing, so draw them all
    const cull = settings.cull && root.device.features.has('indirect-first-instance');
    const position = tgpu.fn(
      [],
      d.vec3f,
    )(() => {
      'use gpu';
      return d.vec3f(cameras.current.$.position);
    });
    const start = source.with(eye, viewer ? position.pipe(viewer.inject()) : position);

    const build = (into: Into): passes.Built => {
      const { depthOnly } = into;
      const colored = !depthOnly && into.out?.color !== undefined;
      const covers = !depthOnly && (prepass || !colored) && !translucent;
      const multisampled = into.samples > 1;
      if (translucent && !colored) {
        throw new Error(
          `A renderer with blend: '${blend}' leaves depth alone; add it to passes with colour.`,
        );
      }

      const described = start.pipe(into.inject());
      const cfg = (settings.shade ? described.with(shading, settings.shade) : described)
        .pipe(fills)
        .with(blended, translucent)
        .with(clearing, blend === 'clear');

      // A shadow's camera is the light's, which can't measure how far a viewer stands
      const levels = cull === true && lods && (!depthOnly || viewer !== undefined);
      let culling: Culling | undefined;
      /** Builds the lists once the pool has its models, whose levels size them. */
      const culled = () => {
        if (!cull) return undefined;
        if (!culling) {
          culling = createCulling(root, cfg.with(levelled, levels), {
            pool,
            capacity,
            layers: into.layers,
            levels: levels ? Math.max(...pool.parts.map(({ level }) => level)) + 1 : 1,
            listed,
            modelOf: (slot) => {
              'use gpu';
              return (kind as unknown as ShaderRow<unknown>).model(slot);
            },
            seen: shadersFor().seen,
            active: into.active,
          });
          cullings.push(culling);
        }
        return culling;
      };

      /** Fills the reading of a mesh's look, shared by every pipeline that draws it. */
      const sourceOf = (look: Look) => {
        const entries = culled()?.culled.as('readonly') ?? listed;
        const row = (instanceIndex: number) => {
          'use gpu';
          return entries.$[instanceIndex & ENTRY_MASK];
        };
        return cfg.with(rowOf, row).with(cutting, look.masked).with(twoSided, look.doubleSided);
      };

      const castOf = (look: Look) => {
        const shaders = shadersFor(look.surface);
        const { Vertex, at } = shaders;
        const shared = { ...looksOf(look, 'cast'), Vertex, at, invariant: true };
        if (shaders.surfaced) {
          return into.pipeline({ ...shared, pixelOf: shaders.placing, depthOf }, sourceOf(look));
        }
        if (look.masked || shaders.cuts) {
          return into.pipeline({ ...shared, cutout: shaders.cutAway }, sourceOf(look));
        }
        return into.pipeline(
          { ...looksOf(look, 'cast'), Vertex: Cast, at: shaders.cast },
          sourceOf(look),
        );
      };

      const visible = (look: Look, what?: string) => {
        const { Vertex, at, kept } = shadersFor(look.surface);
        // A multisampled fade hands over samples, which WebGPU won't mix with alpha to coverage
        const hands = look.fades && multisampled && !translucent;
        return {
          stages: { ...looksOf(look, what), Vertex, at, color: passes.shaded, invariant: true },
          sampled: hands ? { sampleMask: kept } : undefined,
          source: sourceOf(look)
            .with(texturing, look.textured)
            .with(covering, multisampled)
            .with(fading, !look.fades ? 'none' : hands ? 'samples' : 'pixels'),
          kept,
        };
      };
      const coverOf = (look: Look) => {
        const { stages, sampled, source: reading, kept } = visible(look, 'cover');
        // Alpha to coverage reads the colour target, so outputs alone take their samples by mask
        const coverage = colored
          ? { writeMask: 0, ...(sampled ?? { alphaToCoverage: true }) }
          : multisampled && { sampleMask: kept };
        return into.pipeline(
          { ...stages, pixelOf: shadersFor(look.surface).covered, ...coverage },
          reading,
        );
      };
      const colorOf = (look: Look) => {
        const { stages, sampled, source: reading } = visible(look);
        const { lit, cuts } = shadersFor(look.surface);
        return into.pipeline(
          {
            ...stages,
            pixelOf: lit,
            ...sampled,
            ...(translucent && { translucent: true }),
            ...(cuts && !translucent && !covers && !sampled && { alphaToCoverage: true }),
            depthStencil: covers
              ? { depthWriteEnabled: false, depthCompare: 'equal' }
              : translucent
                ? { depthWriteEnabled: false }
                : {},
          },
          reading.with(cutting, look.masked && !covers).with(prepassed, covers),
        );
      };

      /** The pipelines that draw a mesh, in the order a pass sets them. */
      const stages = depthOnly
        ? [castOf]
        : [...(covers ? [coverOf] : []), ...(colored ? [colorOf] : [])];
      const pipelinesOf = stages.map((stage) => {
        const byLook = new Map<string, Map<Surface | undefined, TgpuRenderPipeline>>();
        const byPart: TgpuRenderPipeline[] = [];
        return ({ index, mesh }: Part, fades: boolean) => {
          const known = byPart[index];
          if (known) return known;
          const { surface, doubleSided, masked: cut, textured } = mesh;
          const look: Look = { surface, doubleSided, masked: cut, textured, fades };
          const key = `${doubleSided} ${cut} ${!depthOnly && textured} ${fades}`;
          let bySurface = byLook.get(key);
          if (!bySurface) byLook.set(key, (bySurface = new Map()));
          let pipeline = bySurface.get(surface);
          if (!pipeline) {
            // On the pipeline, for one set on the pass would outlast it and win over later drawings'
            pipeline = stage(look).withIndexBuffer(pool.indices);
            bySurface.set(surface, pipeline);
          }
          return (byPart[index] = pipeline);
        };
      });
      /** Whether a part shares a crossfade with another level, which depth-only passes skip. */
      const fadesOf = (part: Part) => levels && !depthOnly && part.fades;
      const reads = ({ masked: cut, textured, surface }: Mesh) =>
        surface !== undefined || (depthOnly ? cut : textured);

      return {
        prepare(target) {
          if (!history || 'encoder' in target) flush(target);
          const lists = culled();
          if (!lists) return;
          const pass = encoderOf(target).beginComputePass();
          lists.record(pass, packed[0]);
          pass.end();
        },

        draw(pass, layer) {
          const draws = culled()?.draws;
          for (const pipelineOf of pipelinesOf) {
            let set: TgpuRenderPipeline | undefined;
            for (const { model, slots, first } of runs) {
              if (slots.length === 0) continue;
              for (const part of model.parts) {
                const { mesh, level, index } = part;
                if (level > 0 && !levels) break;
                const pipeline = pipelineOf(part, fadesOf(part));
                if (pipeline !== set) pass.setPipeline((set = pipeline));
                if (reads(mesh)) pass.setBindGroup(pool.texturesOf(mesh.index));
                if (draws) {
                  pass.drawIndexedIndirect(draws, (layer * 256 + index) * RECORD * 4);
                } else {
                  const { indexCount, firstIndex, baseVertex } = mesh;
                  const instance = ((index << ENTRY_BITS) | first) >>> 0;
                  pass.drawIndexed(indexCount, slots.length, firstIndex, baseVertex, instance);
                }
              }
            }
          }
        },

        async initAsync(compile = pipelines.compile) {
          const lists = culled();
          // A set can add any model later, but shows a card alone only when it already does
          const drawn = pool.models.flatMap(({ index, meshes: [first], parts }) =>
            first.surface && !runOf[index]
              ? []
              : parts.filter(({ level }) => level === 0 || levels),
          );
          const made = new Set(
            drawn.flatMap((part) => pipelinesOf.map((of) => of(part, fadesOf(part)))),
          );
          await compile(lists ? [...made, lists] : [...made]);
        },

        destroy: () => culling?.destroy(),
      };
    };

    return { build, pipe: (fill) => make(settings, (cfg) => fill(fills(cfg))) };
  };

  const destroy = () => {
    rows.destroy();
    listing.destroy();
    for (const culling of cullings) culling.destroy();
  };

  return {
    ...rows,
    kind,

    get count() {
      return rows.count;
    },

    get span() {
      return rows.span;
    },

    add(model: Model, values?: Values<K>) {
      if (pool.models[model.index] !== model) {
        throw new Error('The model belongs to another pool.');
      }
      if (posed && model.meshes.some((mesh) => !mesh.skinned && !mesh.surface)) {
        throw new Error(`The kind '${name}' uses pose and requires a mesh with joints.`);
      }
      const id = rows.add(rowValues({ ...values, model: model.index } as Values));
      let run = runOf[model.index];
      if (!run) runs.push((run = runOf[model.index] = { model, slots: [], first: 0 }));
      const slot = rows.slotOf(id);
      modelAt[slot] = model.index;
      orderAt[slot] = run.slots.length;
      run.slots.push(slot);
      changed = true;
      return id;
    },

    write: (id: Id<K>, values: Values<K>) => rows.write(id, rowValues(values)),

    remove(id: Id<K>) {
      unlist(rows.slotOf(id));
      rows.remove(id);
    },

    clear() {
      rows.clear();
      for (const run of runs) run.slots.length = 0;
      changed = true;
    },

    flush,
    renderer: (settings: RendererOptions = {}) => make(settings, (cfg) => cfg),

    destroy,
    [Symbol.dispose]: destroy,
  } as unknown as Instances<K, H>;
}
