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
 * @binds 2 storage, 2 uniform: a culling renderer's marking kernel, where `place`, `bounds` and
 * `distance` run: the live rows, its scratch, the pool's materials and the first layer it lists
 * @requires indirect-first-instance option `cull: true` draws indirectly; without the feature it
 * warns and draws every instance at its nearest level
 * @owns a table, a buffer, culling buffers, culling pipelines, culling bind groups: the rows and the
 * live ones by model; and for each pass a renderer is added to, its pipelines, colour, with a depth
 * pipeline before it with `prepass`, or depth alone, and with `cull` 3 buffers, 2 kernels, and a
 * uniform and bind group per layer
 * @records what each pass built of a renderer, in that pass, after uploading what changed. With
 * `cull` it has a `prepare`, which dispatches two kernels before, once per run of active layers
 */

import * as cameras from '../cameras.ts';
import * as passes from '../passes.ts';
import * as pipelines from '../pipelines.ts';
import * as table from '../table.ts';
import { type Props, type RowId, type TableDef } from '../table.ts';
import { type Inject } from '../inject.ts';
import {
  d,
  std,
  tgpu,
  type TgpuCommandEncoder,
  type TgpuComputePass,
  type TgpuRenderPipeline,
  type TgpuRoot,
} from 'typegpu';
import { type Frame } from '../frames.ts';
import { createCulling, type Culling } from './culling.ts';
import { antialiased, colorAt, cutBelow, mappedNormal, masked, texturedBy } from './materials.ts';
import {
  boundsOf,
  colorAt as vertexColorAt,
  MOST,
  partAt,
  partsOf,
  Placement,
  positionAt,
  Sphere,
  uv1At,
  vertexAt,
  type Mesh,
  type MeshPool,
  type Model,
  type Part,
  type Surface,
  type Vertex,
} from './meshPool.ts';
import { Material, Point, Shaded, shade as shaded, shadeClear } from './shading.ts';

export { Placement, Sphere } from './meshPool.ts';

/** Words in a `drawIndexedIndirect` record. */
const RECORD = 5;
/** The bits of an instance index below its part, which hold an entry of a list. */
const ENTRY_BITS = 24;
const ENTRY_MASK = d.u32(0xffffff);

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

/** This type describes a pixel of an instance, as `material` reads it. */
export interface Pixel<I> {
  /** Holds the point on the mesh, or the one its surface shows. */
  readonly point: Point;
  /** Holds the transform, material and custom fields of the instance. */
  readonly instance: I;
  /** Holds the pool index of the mesh, as in `model.meshes[0].index`. */
  readonly mesh: number;
  /** Holds the values interpolated from `carry`, else the vertex colour of a mesh with one, else 0. */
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
   * Moves a vertex in object space, before the instance transform, in every pass: `poses.skinned`
   * for a pose, a bend for wind, or one after the other. `vertexIndex` indexes the pool, as in
   * `meshPool.vertexAt`. A mesh whose `surface` has a `deform` keeps that. Default the mesh's vertex.
   * @gpu
   */
  readonly deform?: (vertex: Vertex, instance: I, vertexIndex: number) => Vertex;
  /**
   * Returns the sphere culling tests, in object space as `deform` is. `base` surrounds the model's
   * box. A kind with `deform` needs this function to cull: `poses.around` for a pose. Default
   * `base`.
   * @gpu
   */
  readonly bounds?: (instance: I, base: Sphere) => Sphere;
  /**
   * Returns four values to interpolate between vertices and hand to `material` as
   * `pixel.carried`, such as from a buffer of your own. It takes the place of a mesh's vertex
   * colours, which `meshPool.colorAt(vertexIndex)` reads. Default those colours, which multiply
   * `base`, and none for a mesh without them, which passes four fewer floats.
   * @gpu
   */
  readonly carry?: (vertexIndex: number, instance: I) => d.v4f;
  /**
   * Returns the material at a pixel. `base` combines the look of the instance and its mesh with the
   * mesh textures, as `materials.textured` does, or is what the mesh's `surface` shows. Default
   * `base`.
   * @gpu
   */
  readonly material?: (pixel: Pixel<I>, base: Material) => Material;
}

export interface KindOptions<H extends Props, D extends Props, M extends Moved> extends Hooks<
  InstanceOf<NoInfer<H>, NoInfer<D>, M>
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

type Shaders = ReturnType<typeof shadersOf>;

/** This type combines an instance table definition with its hooks. It needs no root. */
export type Kind<
  N extends string = string,
  H extends Props = {},
  D extends Props = {},
  M extends Moved = Moved,
> = TableDef<N, HostOf<H, M>, DeviceOf<D, M>> & {
  readonly '~kind': {
    /** Builds the shaders of meshes with a surface or without, and with vertex colours or without. */
    readonly shadersFor: (surface?: Surface, colored?: boolean) => Shaders;
    /** Indicates whether `deform` can move vertices beyond the mesh boxes without `bounds`. */
    readonly unbounded: boolean;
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
  /**
   * Sets one scale factor for all axes or a separate factor per axis. A negative one mirrors the
   * model, which turns its triangles over, so its materials must be `doubleSided`.
   */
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
   * Draws only what each pass's camera sees, and each model's level of detail for its
   * `distance`. Without it, a renderer draws every instance at its nearest level. So does one on a
   * device without `indirect-first-instance`, which logs a warning. Default false.
   */
  readonly cull?: boolean;
  /**
   * Sets the view levels of detail measure distance from. Default the pass's camera. A shadow's
   * camera is the light's, so without this shadows draw every instance at its nearest level.
   */
  readonly eye?: cameras.View;
  /**
   * Draws depth before colour, so each pixel shades once where instances overlap, such as cards or
   * masked leaves. Opaque renderers only. Default false.
   */
  readonly prepass?: boolean;
}

/** Draws a set of instances. Add it to each pass that shows them. */
export type Renderer = passes.Fillable<Corner>;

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
   * call it yourself only before a kernel reads the rows or a render bundle replays. With
   * `history`, call it once a frame before both, as it takes the frame.
   */
  readonly flush: true extends H
    ? (target: Frame | TgpuCommandEncoder) => void
    : (target?: Frame | TgpuCommandEncoder) => void;
  /** Creates a renderer, which every pass that shows the instances can share. */
  renderer(options?: RendererOptions): Renderer;
}

/**
 * Lights the renderer's surfaces, `shading.shade` by default, with the lighting piped into its
 * pass. Fill it for one renderer: `renderer().pipe((cfg) => cfg.with(instances.shade, unlit))`.
 */
export const shade = /* @__PURE__ */ tgpu.slot<(material: Material, point: Point) => d.v3f>(shaded);

/**
 * Returns the distance that picks the level of detail of the instance at `row`, which stands
 * `metres` from the eye, `metres` by default. Fill it for one renderer, with 0 to keep an instance
 * at its nearest level.
 */
export const distance = /* @__PURE__ */ tgpu.slot<(row: number, metres: number) => number>(
  (_row, metres) => {
    'use gpu';
    return metres;
  },
);

const rowOf = tgpu.slot<(entry: number) => number>();
const blended = tgpu.slot(false);
const clearing = tgpu.slot(false);
const texturing = tgpu.slot(false);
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

const depthOf = (position: d.v4f) => {
  'use gpu';
  const clip = cameras.toClip(position.xyz);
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

function shadersOf<I>(
  Row: ShaderRow<I>,
  PixelOf: d.WgslStruct,
  hooks: Hooks<I>,
  surface: Surface | undefined,
  colored: boolean,
) {
  const { place, bounds, material } = hooks;
  const tinted = colored && !hooks.carry;
  const carry = tinted ? vertexColorAt : hooks.carry;
  const turn = surface?.deform;
  const deform = turn ? undefined : hooks.deform;
  const show = surface?.show;
  const cuts = surface !== undefined && !surface.solid;

  const placementOf = (row: number) => {
    'use gpu';
    if (place !== undefined) return Placement(place(Row.row(row)));
    return Placement({
      rotation: Row.rotation(row),
      position: Row.position(row),
      scale: Row.scale(row),
    });
  };

  const at = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    const row = rowOf.$(instanceIndex);
    const part = instanceIndex >>> ENTRY_BITS;
    const where = placementOf(row);
    let local = vertexAt(vertexIndex);
    if (turn !== undefined) local = turn(local, where, row);
    if (deform !== undefined) local = deform(local, Row.row(row), vertexIndex);
    const world = placed(where, local.position);
    let position = cameras.toClip(world);
    if (std.allEq(where.scale, d.vec3f())) position = d.vec4f(HIDDEN);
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
    let local = positionAt(vertexIndex);
    if (deform !== undefined) {
      local = d.vec3f(deform(vertexAt(vertexIndex), Row.row(row), vertexIndex).position);
    }
    return Cast({ position: cameras.toClip(placed(placementOf(row), local)) });
  };

  /** The colour of the vertices around a pixel, for the look to multiply. */
  const tintOf = (corner: Corner) => {
    'use gpu';
    if (tinted) return d.vec4f((corner as Carrying).carried);
    return d.vec4f(1);
  };

  const opacityOf = (corner: Corner) => {
    'use gpu';
    const given = Row.opacity(corner.row);
    return std.select(given, partAt(corner.part).opacity, given < 0) * tintOf(corner).w;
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
      color: std.select(color, own.color, color.x < 0) * tintOf(corner).xyz,
      roughness: std.select(roughness, own.roughness, roughness < 0),
      emission: std.select(emission, own.emission, emission.x < 0),
      metallic: std.select(metallic, own.metallic, metallic < 0),
      occlusion: 1,
    });
    if (texturing.$) return texturedBy(factors, point, sampled);
    return factors;
  };

  const distanceOf = (row: number) => {
    'use gpu';
    return distance.$(row, std.distance(eye.$, placementOf(row).position));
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
  const kept = (corner: Corner, shown: d.v4f) => {
    'use gpu';
    const range = keptRange(corner);
    const count = d.u32(passes.sampleCount.$);
    let samples = d.u32(0);
    for (let sample = d.u32(0); sample < count; sample++) {
      const threshold = (d.f32(sample) + 0.5) / d.f32(count);
      if (threshold >= range.x && threshold < range.y) samples = samples | (d.u32(1) << sample);
    }
    if (cuts && !blended.$) samples = coveredSamples(samples, shown.w);
    return samples;
  };

  /** What a pixel shows before the kind's `material`. The mesh's mask discards it. */
  const shownAt = (corner: Corner, point: Point) => {
    'use gpu';
    let sampled = d.vec4f(1);
    if (texturing.$ || cutting.$) sampled = colorAt(corner.uv, corner.uv1);
    if (cutting.$) {
      if (cutBelow(sampled.a, opacityOf(corner))) std.discard();
    }
    const base = standard(corner, point, sampled);
    if (show !== undefined) return show(point, placementOf(corner.row), base, corner.row);
    return Shaded({ point, material: base, coverage: 1 });
  };

  const lit = (corner: Corner) => {
    'use gpu';
    handOver(corner);
    const here = shownAt(corner, pointOf(corner));
    let coverage = d.f32(1);
    if (cuts && !prepassed.$) coverage = shareOf(here.coverage);
    let made = Material(here.material);
    if (material !== undefined) made = material(pixelOf(corner, here.point), made);
    made = antialiased(made, here.point.normal);
    if (clearing.$) {
      return shadeClear(made, here.point, opacityOf(corner)) * coverage;
    }
    const color = shade.$(made, here.point);
    if (blended.$) {
      const opacity = opacityOf(corner) * coverage;
      return d.vec4f(color * opacity, opacity);
    }
    return d.vec4f(color, coverage);
  };

  /** What a prepass writes: the coverage alone. */
  const covered = (corner: Corner) => {
    'use gpu';
    handOver(corner);
    let coverage = d.f32(1);
    if (cuts) {
      coverage = shareOf(shownAt(corner, pointOf(corner)).coverage);
    } else if (cutting.$) {
      if (masked(corner.uv, corner.uv1, opacityOf(corner))) std.discard();
    }
    return d.vec4f(0, 0, 0, coverage);
  };

  /** Tells a pass of depth alone what a mask cut away. */
  const cutAway = (corner: Corner) => {
    'use gpu';
    handOver(corner);
    if (cutting.$) return masked(corner.uv, corner.uv1, opacityOf(corner));
    return false;
  };

  /** Gives a pass of depth alone the point a surface shows. */
  const placing = (corner: Corner) => {
    'use gpu';
    handOver(corner);
    const here = shownAt(corner, pointOf(corner));
    if (cuts) {
      if (here.coverage < 0.5) std.discard();
    }
    return d.vec4f(here.point.position, 1);
  };

  const seen = (row: number, level: number) => {
    'use gpu';
    const where = placementOf(row);
    if (std.allEq(where.scale, d.vec3f())) return false;
    const model = Row.model(row);
    const drawn = partsOf(model, level);
    if (drawn.y === 0) return false;
    if (levelled.$) {
      const part = partAt(drawn.x);
      const fades = std.select(d.f32(0.5), d.f32(0), passes.biased.$);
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
    const center = (low + high) * 0.5;
    const half = (high - low) * 0.5;
    const view = cameras.current.$;
    if (bounds !== undefined) {
      const sphere = bounds(Row.row(row), Sphere({ center, radius: std.length(half) }));
      const scale = std.abs(where.scale);
      const most = std.max(scale.x, std.max(scale.y, scale.z));
      return cameras.sees(view, placed(where, sphere.center), sphere.radius * most);
    }
    return cameras.sees(view, placed(where, center), std.length(half * where.scale));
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
    seen,
  };
}

const BASE = new Set([...Object.keys(placement), ...Object.keys(looks)]);

/**
 * Defines an instance kind with custom fields, transform ownership and hooks for vertex motion or
 * materials. `name` brands set ids, as in `Id<typeof Fish>`, and labels the table and WGSL. Throws
 * if a custom field duplicates a built-in one.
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

  const made = [new Map<Surface | undefined, Shaders>(), new Map<Surface | undefined, Shaders>()];
  const shadersFor = (surface?: Surface, colored = false) => {
    const bySurface = made[Number(colored)];
    let shaders = bySurface.get(surface);
    if (!shaders) {
      bySurface.set(surface, (shaders = shadersOf<I>(Row, PixelOf, hooks, surface, colored)));
    }
    return shaders;
  };

  return Object.assign(Row, {
    '~kind': {
      shadersFor,
      unbounded: hooks.deform !== undefined && hooks.bounds === undefined,
      moved: transform,
    },
  });
}

/** The kind of a set created without one, with a transform and a look. */
export const Instance: Plain = /* @__PURE__ */ define('Instance');

/** What a mesh needs of its pipeline, which meshes of the same look share. */
interface Look {
  readonly surface: Surface | undefined;
  readonly doubleSided: boolean;
  readonly masked: boolean;
  readonly textured: boolean;
  readonly tinted: boolean;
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
  const { shadersFor, unbounded } = kind['~kind'];
  const { capacity, history = false } = options;

  const rowValues = (given: Values): table.Values<K> => {
    const { scale } = given;
    const values = typeof scale === 'number' ? { ...given, scale: [scale, scale, scale] } : given;
    return values as table.Values<K>;
  };
  const rows = table.create(root, kind, {
    capacity,
    history: history as boolean,
    // `flush` uploads the rows with the listing, so a scope never uploads one without the other
    upload: 'manual',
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
  let warned = false;
  const cullings = new Set<Pick<Culling, 'destroy'>>();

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

  /** Uploads what changed for a pass that draws the set. Only the author has the frame of `history`. */
  const refresh = () => {
    if (!history) return flush();
    if (!changed) return;
    throw new Error(
      `The set '${name}' keeps history and gained or lost instances since its last flush. Call \`flush(frame)\` once a frame, before the passes that draw it.`,
    );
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

  const looksOf = (look: Look, what?: string) => ({
    label: [
      name,
      what,
      look.surface && 'surface',
      look.doubleSided && 'two-sided',
      look.masked && 'masked',
    ]
      .filter(Boolean)
      .join(' '),
    primitive: { cullMode: look.doubleSided ? 'none' : 'back' } as const,
  });

  /** The levels to list for each layer, 1 unless `picks`. An instance index must reach every list. */
  const levelsOf = (layers: number, picks: boolean) => {
    const levels = picks ? Math.max(0, ...pool.parts.map(({ level }) => level)) + 1 : 1;
    const lists = layers * levels;
    const most = Math.floor((ENTRY_MASK + 1) / lists);
    if (capacity <= most) return levels;
    throw new RangeError(
      `Culling lists the set's ${capacity} instances for each layer and level of detail, ${lists} lists here, and a draw reaches 2^24 entries. Give '${name}' a capacity of ${most} at most.`,
    );
  };

  /** Lists what each layer and level of a pass sees, with an indirect draw per part. */
  const cullingOf = (into: passes.Pass, picks: boolean) => {
    const { layers } = into;
    const levels = levelsOf(layers, picks);
    const drawBuffer = root
      .createBuffer(d.arrayOf(d.u32, MOST * RECORD * layers))
      .$usage('storage', 'indirect')
      .$name('draws');
    const draws = drawBuffer.as('mutable');
    const { model } = kind as unknown as ShaderRow<unknown>;
    const { seen } = shadersFor();
    // Each invocation reads the layer it culls for, not the layer of a pass
    const culledLayer = tgpu.privateVar(d.u32);
    const layerOf = tgpu
      .fn(
        [],
        d.u32,
      )(() => culledLayer.$)
      .$name('culledLayer');

    const culling: Culling = createCulling(
      root,
      root.pipe(into.inject()).with(levelled, picks).with(passes.layer, layerOf),
      {
        capacity,
        groups: MOST,
        lists: layers * levels,
        listed,
        groupOf: model,
        seen: (slot, list) => {
          'use gpu';
          culledLayer.$ = std.intdiv(list, levels);
          return seen(slot, list % levels);
        },
        found: (list, shown, first, count) => {
          'use gpu';
          const parts = partsOf(shown, list % levels);
          for (let part = parts.x; part < parts.x + parts.y; part++) {
            const record = (std.intdiv(list, levels) * MOST + part) * RECORD;
            draws.$[record + 1] = count;
            draws.$[record + 4] = (part << ENTRY_BITS) | first;
          }
        },
        active: (list) => into.active(Math.floor(list / levels)),
      },
    );

    /** How many parts have their mesh's ranges in the draws. */
    let drawable = 0;
    const made = {
      ...culling,
      draws: drawBuffer,

      /** Whether the lists still hold every level, which the pool can add. */
      fits: () => pool.parts.length === drawable || levelsOf(layers, picks) === levels,

      writeRanges() {
        const { length } = pool.parts;
        if (length === drawable) return;
        const words = new Uint32Array(length * RECORD);
        for (const { index, mesh } of pool.parts) {
          words.set([mesh.indexCount, 0, mesh.firstIndex, mesh.baseVertex, 0], index * RECORD);
        }
        for (let k = 0; k < layers; k++) {
          root.device.queue.writeBuffer(root.unwrap(drawBuffer), k * MOST * RECORD * 4, words);
        }
        drawable = length;
      },

      destroy() {
        culling.destroy();
        drawBuffer.destroy();
      },
    };
    cullings.add(made);
    return made;
  };

  const make = (settings: RendererOptions, fills: Inject = (cfg) => cfg): Renderer => {
    const { blend = 'opaque', eye: viewer, prepass = false } = settings;
    const translucent = blend !== 'opaque';
    if (settings.cull && unbounded) {
      throw new Error(`The kind '${name}' uses deform. Supply bounds before enabling culling.`);
    }
    // Without the feature an indirect draw past the first instance draws nothing, so draw them all
    const indirect = root.device.features.has('indirect-first-instance');
    if (settings.cull && !indirect && !warned) {
      warned = true;
      console.warn(
        `The device lacks 'indirect-first-instance', so culled '${name}' instances all draw, at their nearest level. Request it: \`tgpu.init({ device: { optionalFeatures: ['indirect-first-instance'] } })\`.`,
      );
    }
    const cull = settings.cull && indirect;
    const position = tgpu.fn(
      [],
      d.vec3f,
    )(() => {
      'use gpu';
      return d.vec3f(cameras.current.$.position);
    });
    const own: Inject = (cfg) =>
      cfg
        .pipe(pool.inject())
        .pipe(rows.inject())
        .with(eye, viewer ? position.pipe(viewer.inject()) : position)
        .with(blended, translucent)
        .with(clearing, blend === 'clear');

    const build = (into: passes.Pass): passes.Drawn => {
      const pass = into.pipe(fills).pipe(own);
      const { targets, depthStencil, multisample } = pass.state;
      const colored = targets !== undefined && 'color' in targets;
      const covers = !translucent && (!colored || (prepass && depthStencil !== undefined));
      const multisampled = multisample !== undefined;
      if (translucent && !colored) {
        throw new Error(
          `A renderer with blend: '${blend}' leaves depth alone; add it to passes with colour.`,
        );
      }

      // A shadow's camera is the light's, which can't measure how far a viewer stands
      const picks = cull === true && (!pass.biased || viewer !== undefined);
      if (cull) levelsOf(pass.layers, picks);
      const culled: ReturnType<typeof cullingOf>[] = [];
      /**
       * The lists, built once the pool has its models, whose levels size them. A level added later
       * takes new ones, and new pipelines to read them, and the frame may still use the old.
       */
      const lists = () => {
        if (cull && !culled.at(-1)?.fits()) {
          culled.push(cullingOf(pass, picks));
          pipelinesOf = pipelinesFor();
        }
        return culled.at(-1);
      };

      /** Fills the reading of a mesh's look, shared by every pipeline that draws it. */
      const reading = (look: Look) => {
        const entries = lists()?.visible.as('readonly') ?? listed;
        const row = (instanceIndex: number) => {
          'use gpu';
          return entries.$[instanceIndex & ENTRY_MASK];
        };
        return pass.pipe((cfg) =>
          cfg.with(rowOf, row).with(cutting, look.masked).with(twoSided, look.doubleSided),
        );
      };

      const castOf = (look: Look) => {
        const {
          Vertex,
          at,
          cast,
          cutAway: cutout,
          placing,
        } = shadersFor(look.surface, look.tinted);
        const named = looksOf(look, 'cast');
        const shown = reading(look).pipe((cfg) => cfg.with(fading, look.fades ? 'pixels' : 'none'));
        if (look.surface)
          return shown.pipeline({ ...named, Vertex, at, pixelOf: placing, depthOf });
        if (look.masked || look.fades) return shown.pipeline({ ...named, Vertex, at, cutout });
        return shown.pipeline({ ...named, Vertex: Cast, at: cast });
      };

      const visible = (look: Look, what?: string) => {
        const { Vertex, at, kept } = shadersFor(look.surface, look.tinted);
        // A multisampled fade hands over samples, which WebGPU won't mix with alpha to coverage
        const hands = look.fades && multisampled && !translucent;
        return {
          stages: { ...looksOf(look, what), Vertex, at, ...(hands && { sampleMask: kept }) },
          hands,
          kept,
          shown: reading(look).pipe((cfg) =>
            cfg
              .with(texturing, look.textured)
              .with(covering, multisampled)
              .with(fading, !look.fades ? 'none' : hands ? 'samples' : 'pixels'),
          ),
        };
      };
      const coverOf = (look: Look) => {
        const { stages, hands, kept, shown } = visible(look, 'cover');
        return shown.pipeline({
          ...stages,
          pixelOf: shadersFor(look.surface, look.tinted).covered,
          // Alpha to coverage reads the colour target, so other passes take their samples by mask
          ...(colored
            ? { only: 'depth', alphaToCoverage: !hands }
            : multisampled && { sampleMask: kept }),
        });
      };
      const colorOf = (look: Look) => {
        const { stages, hands, shown } = visible(look);
        const { lit, cuts } = shadersFor(look.surface, look.tinted);
        return shown
          .pipe((cfg) => cfg.with(cutting, look.masked && !covers).with(prepassed, covers))
          .pipeline({
            ...stages,
            pixelOf: lit,
            ...(translucent && { blend: pipelines.blend.over }),
            alphaToCoverage: cuts && !translucent && !covers && !hands,
            ...(covers && { depthStencil: { depthWriteEnabled: false, depthCompare: 'equal' } }),
          });
      };
      /** The pipelines that draw a mesh, in the order a pass sets them. */
      const stages = targets
        ? [...(covers ? [coverOf] : []), ...(colored ? [colorOf] : [])]
        : [castOf];
      const pipelinesFor = () =>
        stages.map((stage) => {
          const byLook = new Map<string, Map<Surface | undefined, TgpuRenderPipeline>>();
          const byPart: TgpuRenderPipeline[] = [];
          return ({ index, mesh }: Part, fades: boolean) => {
            // A level added later can make the one before it fade
            const at = fades ? index + MOST : index;
            const known = byPart[at];
            if (known) return known;
            const { surface, doubleSided, masked: cut, colored: tinted } = mesh;
            const textured = mesh.textured && targets !== undefined;
            const look: Look = { surface, doubleSided, masked: cut, textured, tinted, fades };
            const key = `${doubleSided} ${cut} ${textured} ${tinted} ${fades}`;
            let bySurface = byLook.get(key);
            if (!bySurface) byLook.set(key, (bySurface = new Map()));
            let pipeline = bySurface.get(surface);
            if (!pipeline) {
              // On the pipeline, for one set on the pass would outlast it and win over later drawings'
              pipeline = stage(look).withIndexBuffer(pool.indices);
              bySurface.set(surface, pipeline);
            }
            return (byPart[at] = pipeline);
          };
        });
      let pipelinesOf = pipelinesFor();
      /** Whether a part shares a crossfade with another level, which shadows skip. */
      const fadesOf = (part: Part) => picks && !pass.biased && part.fades;
      const reads = ({ masked: cut, textured, surface }: Mesh) =>
        surface !== undefined || (targets ? textured : cut);

      return {
        ...(cull && {
          prepare(kernels: TgpuComputePass) {
            refresh();
            const culling = lists()!;
            culling.writeRanges();
            culling.record(kernels, packed[0]);
          },
        }),

        draw(commands, layer) {
          refresh();
          const draws = lists()?.draws;
          for (const pipelineOf of pipelinesOf) {
            let set: TgpuRenderPipeline | undefined;
            for (const { model, slots, first } of runs) {
              if (slots.length === 0) continue;
              for (const part of model.parts) {
                const { mesh, level, index } = part;
                if (level > 0 && !picks) break;
                const pipeline = pipelineOf(part, fadesOf(part));
                if (pipeline !== set) commands.setPipeline((set = pipeline));
                if (reads(mesh)) commands.setBindGroup(pool.texturesOf(mesh.index));
                if (draws) {
                  commands.drawIndexedIndirect(draws, (layer * MOST + index) * RECORD * 4);
                } else {
                  const { indexCount, firstIndex, baseVertex } = mesh;
                  const instance = ((index << ENTRY_BITS) | first) >>> 0;
                  commands.drawIndexed(indexCount, slots.length, firstIndex, baseVertex, instance);
                }
              }
            }
          }
        },

        async initAsync(compile = pipelines.compile) {
          const culling = lists();
          // A set can add any model later, but shows a card alone only when it already does
          const drawn = pool.models.flatMap(({ index, meshes: [first], parts }) =>
            first.surface && !runOf[index] ? [] : parts.filter(({ level }) => level === 0 || picks),
          );
          const made = new Set(
            drawn.flatMap((part) => pipelinesOf.map((of) => of(part, fadesOf(part)))),
          );
          await compile(culling ? [...made, culling] : [...made]);
        },

        destroy() {
          for (const each of culled) {
            cullings.delete(each);
            each.destroy();
          }
        },
      };
    };

    return Object.assign(build, {
      pipe: (fill: Inject) => make(settings, (cfg) => fill(fills(cfg))),
    }) as Renderer;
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

    live: () => ({
      ...rows.live(),
      span() {
        if (!history) flush();
        return rows.span;
      },
    }),

    add(model: Model, values?: Values<K>) {
      if (pool.models[model.index] !== model) {
        throw new Error('The model belongs to another pool.');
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
    renderer: (settings: RendererOptions = {}) => make(settings),

    destroy,
    [Symbol.dispose]: destroy,
  } as unknown as Instances<K, H>;
}
