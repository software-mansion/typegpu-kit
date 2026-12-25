/**
 * This module captures a model into an atlas and draws it as a camera-facing card, a level of
 * detail for the distance. Each card samples views near the camera direction and receives lighting
 * and shadows like a mesh.
 *
 * @module
 * @binds 1 uniform: the subject's sphere, in the vertex and fragment stages of a renderer that draws
 * cards, beside the atlas's 2 textures and sampler
 * @owns 5 textures, 3 buffers, 1 or 2 samplers, 5 to 8 pipelines, mipmaps, a bind group: the atlas's
 * colours and its normals with depth, the multisampled targets that draw them, the subject's sphere,
 * the extents it is fitted from and its pieces; the atlas's sampler, and the pool's the first time a
 * capture binds its textures; four kernels that fit the sphere, a pipeline for each look of the
 * subject's meshes, one-sided or two-sided, masked or not, that capture it; the mipmaps of each
 * atlas texture; the group a card binds
 * @records `atlas.record(frame)` once while loading, after what moves the subject's poses and
 * before the passes that draw the atlas
 */

import * as cameras from '../cameras.ts';
import * as mipmaps from '../mipmaps.ts';
import * as passes from '../passes.ts';

import { encoderOf, type Frame } from '../frames.ts';
import { type Inject } from '../inject.ts';
import {
  d,
  std,
  tgpu,
  type TgpuCommandEncoder,
  type TgpuRenderPipeline,
  type TgpuRoot,
} from 'typegpu';
import {
  Placement,
  rotate,
  Covered,
  type CardHooks,
  type Pixel,
  type SurfaceHooks,
  type Vertex,
} from './instances.ts';
import { mappedNormal, masked, matte, textured } from './materials.ts';
import {
  boundsOf,
  uv1At,
  vertexAt,
  type MeshPool,
  type Model,
  type Surface,
} from './meshPool.ts';
import * as pipelines from '../pipelines.ts';
import { ordered, unordered } from './ordered.ts';
import { Material, Point, octEncode, octDecode } from './shading.ts';
import { skinned, skinnedPosition, type Id, type Poses } from './poses.ts';

type Triple = readonly [number, number, number];

/**
 * This piece places a model within the captured subject and sets the colour multiplied by its
 * textures.
 */
export interface Piece {
  /** Selects a model from the pool supplied to the capture. */
  readonly model: Model;
  /** Sets the model origin in subject space. Default `[0, 0, 0]`. */
  readonly position?: Triple;
  /**
   * Rotates the model with unit quaternion `[x, y, z, w]`. Default `[0, 0, 0, 1]`, the identity
   * rotation.
   */
  readonly rotation?: readonly [number, number, number, number];
  /** Scales the model before rotation, with one factor or one per axis. Default 1. */
  readonly scale?: number | Triple;
  /**
   * Sets the colour of every mesh in linear colour space. Default each mesh's own, which is white
   * for shapes.
   */
  readonly color?: Triple;
  /**
   * Selects a pose from `options.poses`, or an array with one pose per captured phase. All pose
   * arrays must have the same length. A single pose or no pose repeats in every phase. Default
   * none, which uses the bind pose.
   */
  readonly pose?: Id | readonly Id[];
}

export interface Options {
  /**
   * Supplies the poses selected by pieces. Animate them before `record`, in the same encoder or
   * one submitted earlier. Default none.
   */
  readonly poses?: Poses;
  /** Sets the number of views per side of the atlas grid, from 2 to 16. Default 12. */
  readonly views?: number;
  /**
   * Sets the width and height of each view in texels. It must be a power of two from 16 to 512.
   * Default 128.
   */
  readonly size?: number;
  /**
   * Limits capture directions to the upper hemisphere when true, for subjects viewed from above
   * or the side, such as trees. A value of false captures the full sphere. Default `true`.
   */
  readonly hemisphere?: boolean;
  /** Sets how rough a card shades, from 0 to 1, as the atlas captures colour alone. Default 1. */
  readonly roughness?: number;
}

/**
 * This type selects atlas sampling. `'nearest'` takes 2 samples from the closest view and
 * switches views as the camera turns. `'blended'` takes 6 samples from the three closest views
 * and weights them by distance. `'parallax'` takes 18 samples and uses stored depth to move each
 * view sample along the pixel ray, for subjects seen close up.
 */
export type Sampling = 'nearest' | 'blended' | 'parallax';

/** This atlas holds the captured views of a subject and the card that shows them. */
export interface Atlas extends Disposable {
  /** Shows the captured subject on a card. Draw it from a distance on with `pool.lod`. */
  readonly model: Model;
  initAsync(compile?: pipelines.Compile): Promise<void>;
  /** Gives the number of views per side of the grid. */
  readonly views: number;
  /** Gives the width and height of each view in texels. */
  readonly size: number;
  /**
   * Gives the captured phase count. The kind's `phase` hook selects one per instance, from 0.
   */
  readonly phases: number;
  /**
   * Records the subject bounds, captured views and atlas mipmaps into `target`, a frame or an
   * encoder. The atlas stays blank until submission executes these commands. Record again after
   * poses or textures change.
   */
  record(target: Frame | TgpuCommandEncoder): void;
  /** Destroys the atlas textures, the capture targets and the buffers. */
  destroy(): void;
}

const MSAA = 4;
/** Atlas texels a card's shadow sits behind what it shows. */
const LAG = 12;
/** Threads per workgroup that fit the subject's sphere. */
const FIT = 64;
const oneLayer = (layer: number) => ({
  baseMipLevel: 0,
  mipLevelCount: 1,
  baseArrayLayer: layer,
  arrayLayerCount: 1,
});

const Subject = d.struct({
  center: d.vec3f,
  radius: d.f32,
  half: d.vec3f,
  views: d.u32,
  phases: d.u32,
  hemisphere: d.u32,
});
/** Binds the atlas a card shows, so every card draws through one pipeline. */
const atlasLayout = tgpu
  .bindGroupLayout({
    albedo: { texture: d.texture2dArray(d.f32) },
    normals: { texture: d.texture2dArray(d.f32) },
    filtering: { sampler: 'filtering' },
    subject: { uniform: Subject },
  })
  .$name('atlas');
const subjectShape = tgpu.accessor(Subject, () => atlasLayout.$.subject);
const blending = tgpu.slot(true);
const refining = tgpu.slot(false);
const twoSided = tgpu.slot(false);
const cutting = tgpu.slot(false);

const Basis = d.struct({ right: d.vec3f, up: d.vec3f });

const cornerOf = (corner: number) => {
  'use gpu';
  return d.vec3f(d.vec3u(corner & 1, (corner >>> 1) & 1, (corner >>> 2) & 1)) * 2 - 1;
};

const basisOf = (direction: d.v3f) => {
  'use gpu';
  const pole = std.select(d.vec3f(0, 1, 0), d.vec3f(0, 0, 1), std.abs(direction.y) > 0.999);
  const right = std.normalize(std.cross(pole, direction));
  return Basis({ right, up: std.cross(direction, right) });
};

/**
 * Octahedral encoding folds the lower sphere into the square corners. For a hemisphere, rotate
 * the diamond to fill the square and clamp directions below the horizon to the horizon.
 */
const encode = (direction: d.v3f) => {
  'use gpu';
  if (subjectShape.$.hemisphere !== 0) {
    const above = d.vec3f(direction.x, std.max(direction.y, 0), direction.z);
    const n = above / std.max(std.abs(above.x) + above.y + std.abs(above.z), 1e-6);
    return d.vec2f(n.x + n.z, n.z - n.x) * 0.5 + 0.5;
  }
  return octEncode(direction.xzy) * 0.5 + 0.5;
};

const decode = (uv: d.v2f) => {
  'use gpu';
  const f = uv * 2 - 1;
  if (subjectShape.$.hemisphere !== 0) {
    const x = (f.x - f.y) * 0.5;
    const z = (f.x + f.y) * 0.5;
    return std.normalize(d.vec3f(x, 1 - std.abs(x) - std.abs(z), z));
  }
  return octDecode(f).xzy;
};

const directionOf = (cell: d.v2f) => {
  'use gpu';
  return decode(cell / d.f32(subjectShape.$.views - 1));
};

const layerOf = (cell: d.v2f, phase: number) => {
  'use gpu';
  return (
    std.min(d.u32(phase), subjectShape.$.phases - 1) * subjectShape.$.views * subjectShape.$.views +
    d.u32(cell.y) * subjectShape.$.views +
    d.u32(cell.x)
  );
};

const Views = d.struct({ cells: d.arrayOf(d.vec2f, 3), weights: d.vec3f });

const nearestTo = (direction: d.v3f) => {
  'use gpu';
  return std.round(encode(direction) * d.f32(subjectShape.$.views - 1));
};

const viewsAround = (direction: d.v3f) => {
  'use gpu';
  const last = d.f32(subjectShape.$.views - 1);
  const grid = encode(direction) * last;
  const cell = std.min(std.floor(grid), d.vec2f(last - 1));
  const f = grid - cell;
  const lower = f.x + f.y < 1;
  const corner = std.select(d.vec2f(1), d.vec2f(0), lower);
  const weights = std.select(
    d.vec3f(f.x + f.y - 1, 1 - f.y, 1 - f.x),
    d.vec3f(1 - f.x - f.y, f.x, f.y),
    lower,
  );
  return Views({
    cells: d.arrayOf(d.vec2f, 3)([cell + corner, cell + d.vec2f(1, 0), cell + d.vec2f(0, 1)]),
    weights,
  });
};

const inView = (point: d.v3f, direction: d.v3f, basis: d.Infer<typeof Basis>, radius: number) => {
  'use gpu';
  return d.vec3f(
    std.dot(point, basis.right) / (2 * radius) + 0.5,
    0.5 - std.dot(point, basis.up) / (2 * radius),
    0.5 - std.dot(point, direction) / (2 * radius),
  );
};

const probe = (uv: d.v2f, layer: number, dx: d.v2f, dy: d.v2f) => {
  'use gpu';
  const covered = std.textureSampleGrad(
    atlasLayout.$.albedo,
    atlasLayout.$.filtering,
    uv,
    layer,
    dx,
    dy,
  ).a;
  const kept = std.textureSampleGrad(
    atlasLayout.$.normals,
    atlasLayout.$.filtering,
    uv,
    layer,
    dx,
    dy,
  ).a;
  const depth = kept / std.max(covered, 1e-4);
  return d.vec2f(std.select(0, (0.5 - depth) * 2 * subjectShape.$.radius, covered > 0.01), covered);
};

/** What a view shows along a ray, and how much of the pixel it covers, as `coveredIn` finds. */
const Seen = d.struct({ color: d.vec4f, shape: d.vec4f, at: d.vec3f, covered: d.f32 });

/** Where a ray crosses a view's middle plane, in that view's atlas layer. */
const Crossing = d.struct({
  direction: d.vec3f,
  basis: Basis,
  /** Holds the ray's slope towards the view, below zero. */
  facing: d.f32,
  middle: d.vec2f,
  layer: d.u32,
});

const crossingOf = (cell: d.v2f, start: d.v3f, ray: d.v3f, phase: number) => {
  'use gpu';
  const direction = directionOf(cell);
  const basis = basisOf(direction);
  // Measure height towards the view from its middle plane
  const height = std.dot(start, direction);
  const facing = std.min(std.dot(ray, direction), -1e-3);
  const at = start - ray * (height / facing);
  const middle = inView(at, direction, basis, subjectShape.$.radius).xy;
  return Crossing({ direction, basis, facing, middle, layer: layerOf(cell, phase) });
};

/** How much of the pixel a view covers where the ray crosses its middle plane. */
const coveredIn = (cell: d.v2f, start: d.v3f, ray: d.v3f, phase: number) => {
  'use gpu';
  const crossing = crossingOf(cell, start, ray, phase);
  const middle = crossing.middle;
  const dx = std.dpdx(middle);
  const dy = std.dpdy(middle);
  return std.textureSampleGrad(
    atlasLayout.$.albedo,
    atlasLayout.$.filtering,
    middle,
    crossing.layer,
    dx,
    dy,
  ).a;
};

const seenIn = (cell: d.v2f, start: d.v3f, ray: d.v3f, phase: number) => {
  'use gpu';
  const radius = subjectShape.$.radius;
  const crossing = crossingOf(cell, start, ray, phase);
  const basis = crossing.basis;
  const middle = crossing.middle;
  const layer = crossing.layer;
  const dx = std.dpdx(middle);
  const dy = std.dpdy(middle);

  let uv = d.vec2f(middle);
  let covered = d.f32(-1);
  if (refining.$) {
    // Intersect the ray with the line through two sampled heights so planar surfaces resolve
    // exactly. A ray point at a height above the middle plane projects to `middle + shift * height`
    const shift =
      d.vec2f(std.dot(ray, basis.right), -std.dot(ray, basis.up)) / (2 * radius * crossing.facing);
    const first = probe(middle, layer, dx, dy);
    covered = first.y;
    const near = first.x;
    const next = probe(middle + shift * near, layer, dx, dy).x;
    const bend = 2 * near - next;
    const met = std.select(next, (near * near) / bend, std.abs(bend) > radius * 1e-5);
    uv = middle + shift * std.clamp(met, -radius, radius);
  }

  const color = std.textureSampleGrad(
    atlasLayout.$.albedo,
    atlasLayout.$.filtering,
    uv,
    layer,
    dx,
    dy,
  );
  const shape = std.textureSampleGrad(
    atlasLayout.$.normals,
    atlasLayout.$.filtering,
    uv,
    layer,
    dx,
    dy,
  );

  const across = (uv - 0.5) * (2 * radius);
  const depth = (0.5 - shape.a / std.max(color.a, 1e-4)) * (2 * radius);
  const at = basis.right * across.x - basis.up * across.y + crossing.direction * depth;
  if (!refining.$) covered = color.a;
  return Seen({ color, shape, at, covered });
};

const unplace = (v: d.v3f, rotation: d.v4f, scale: d.v3f) => {
  'use gpu';
  return rotate(d.vec4f(rotation.xyz * -1, rotation.w), v) / scale;
};

/** Where a pixel's ray enters the subject's frame, its direction there and the card's view. */
const Sight = d.struct({ start: d.vec3f, ray: d.vec3f, toward: d.vec3f });

const towardsCamera = (impostor: Placement) => {
  'use gpu';
  return towardsFrom(impostor, subjectShape.$.center);
};

const sightOf = (impostor: Placement, point: Point) => {
  'use gpu';
  const rotation = impostor.rotation;
  const scale = impostor.scale;
  return Sight({
    start: unplace(point.position - impostor.position, rotation, scale) - subjectShape.$.center,
    ray: unplace(point.view, rotation, scale) * -1,
    toward: towardsCamera(impostor),
  });
};

const towardsFrom = (impostor: Placement, local: d.v3f) => {
  'use gpu';
  const world = impostor.position + rotate(impostor.rotation, local * impostor.scale);
  const back = cameras.towards(cameras.current.$, world);
  return std.normalize(unplace(back, impostor.rotation, impostor.scale));
};

/** The hooks that draw a card in place of the mesh a kind would, where the kind places it. */
const cardHooks: SurfaceHooks = <I>(
  placementOf: (row: I) => Placement,
  phaseOf: (row: I) => number,
): CardHooks<I> => {
  return {
    // A phase takes the kind a few reads, so find it once a corner
    carry: (_vertexIndex: number, row: I) => {
      'use gpu';
      return d.vec4f(d.f32(phaseOf(row)), 0, 0, 0);
    },

    // Project the subject box corners onto a camera-facing plane through its centre to size the
    // card
    deform: (vertex: Vertex, row: I) => {
      'use gpu';
      const impostor = placementOf(row);
      const shape = subjectShape.$;
      const toward = towardsCamera(impostor);
      const basis = basisOf(toward);
      let low = d.vec2f(3.4e38);
      let high = d.vec2f(-3.4e38);
      for (let corner = d.u32(0); corner < 8; corner++) {
        const offset = shape.half * cornerOf(corner);
        const back = towardsFrom(impostor, shape.center + offset);
        const crossing =
          offset - back * (std.dot(offset, toward) / std.max(std.dot(back, toward), 1e-3));
        const at = d.vec2f(std.dot(crossing, basis.right), std.dot(crossing, basis.up));
        low = std.min(low, at);
        high = std.max(high, at);
      }
      const at = std.mix(low, high, vertex.uv);
      return shape.center + basis.right * at.x + basis.up * at.y;
    },

    // The surface and its coverage from one set of samples. Depth-only passes read both; colour
    // passes discard by `coverage` first, then read the surface
    '~covered': (pixel: Pixel<I>, base: Material) => {
      'use gpu';
      const point = pixel.point;
      const phase = d.u32(pixel.carried.x + 0.5);
      const impostor = placementOf(pixel.instance);
      const rotation = impostor.rotation;
      const scale = impostor.scale;
      const sight = sightOf(impostor, point);
      const start = sight.start;
      const ray = sight.ray;
      const toward = sight.toward;

      let color = d.vec4f();
      let encoded = d.vec4f();
      let shown = d.vec3f();
      let coverage = d.f32();
      if (blending.$) {
        const around = viewsAround(toward);
        for (const k of tgpu.unroll([0, 1, 2])) {
          const seen = seenIn(around.cells[k], start, ray, phase);
          const weight = around.weights[k];
          color += seen.color * weight;
          encoded += seen.shape * weight;
          shown += seen.at * (seen.color.a * weight);
          coverage += seen.covered * weight;
        }
      } else {
        const seen = seenIn(nearestTo(toward), start, ray, phase);
        color = d.vec4f(seen.color);
        encoded = d.vec4f(seen.shape);
        shown = seen.at * seen.color.a;
        coverage = seen.covered;
      }

      const kept = std.max(color.a, 1e-4);
      const local = (encoded.xyz / kept) * 2 - 1;
      const normal = std.normalize(rotate(rotation, local / scale));

      const material = Material(base);
      material.color = base.color * (color.rgb / kept);
      let position =
        impostor.position + rotate(rotation, (subjectShape.$.center + shown / kept) * scale);
      if (passes.depthOnly.$) {
        // Views of a point disagree on its depth by a few texels, so a card casts that far behind
        // what it shows and doesn't shadow itself
        const texel =
          (2 * subjectShape.$.radius) / d.f32(std.textureDimensions(atlasLayout.$.albedo).x);
        const widest = std.max(std.max(std.abs(scale.x), std.abs(scale.y)), std.abs(scale.z));
        position = position - point.view * (texel * widest * LAG);
      }
      const moved = Point(point);
      moved.position = d.vec3f(position);
      moved.normal = d.vec3f(normal);
      return Covered({ point: moved, material, coverage });
    },

    // The coverage alone, which colour passes discard by before the surface
    coverage: (pixel: Pixel<I>) => {
      'use gpu';
      const phase = d.u32(pixel.carried.x + 0.5);
      const sight = sightOf(placementOf(pixel.instance), pixel.point);
      const start = sight.start;
      const ray = sight.ray;
      const toward = sight.toward;
      if (blending.$) {
        const around = viewsAround(toward);
        let coverage = d.f32(0);
        for (const k of tgpu.unroll([0, 1, 2])) {
          coverage += coveredIn(around.cells[k], start, ray, phase) * around.weights[k];
        }
        return coverage;
      }
      return coveredIn(nearestTo(toward), start, ray, phase);
    },
  };
};

/** One surface for every atlas, as cards differ only in the group they bind. */
const SURFACE: Surface = { '~hooks': cardHooks };

/**
 * Reads the views around each card by `sampling`, `'nearest'` without it.
 *
 * @param sampling how many views a card mixes, and whether it uses their depth
 * @returns a fill you pipe into the renderer
 */
export const sampled =
  (sampling: Sampling): Inject =>
  (cfg) =>
    cfg.with(blending, sampling !== 'nearest').with(refining, sampling === 'parallax');

const PieceData = d.struct({
  position: d.vec3f,
  mesh: d.u32,
  scale: d.vec3f,
  rotation: d.vec4f,
  color: d.vec3f,
  opacity: d.f32,
  pose: d.u32,
  vertices: d.u32,
  firstVertex: d.u32,
  posed: d.u32,
});

/**
 * Creates an atlas that `record` fills with views around `subject`. Each view stores textured
 * colour, coverage, normal and depth. A model is captured whole; a piece list places several.
 * Back faces receive light from their side on double-sided meshes, and masked meshes apply their
 * alpha cutoff.
 *
 * Wait for `model.ready` to include model textures; otherwise, the views use untextured factors.
 * Invalid view counts or sizes, empty subjects, meshes from another pool, invalid poses and
 * excess texture layers throw.
 *
 * @param pool the mesh pool that holds the subject and gains the card
 * @param subject a model of `pool`, or a list of pieces that place several
 * @returns an atlas you record once and destroy
 */
export function create(
  root: TgpuRoot,
  pool: MeshPool,
  subject: Model | readonly Piece[],
  options: Options = {},
): Atlas {
  const { views: count = 12, size = 128, hemisphere = true, roughness = 1 } = options;
  if (!Number.isInteger(count) || count < 2 || count > 16) {
    throw new RangeError(`An atlas has 2 to 16 views along each side, got ${count}.`);
  }
  if (!Number.isInteger(size) || size < 16 || size > 512 || (size & (size - 1)) !== 0) {
    throw new RangeError(
      `An atlas's \`size\` is a power of two from 16 to 512 texels, got ${size}.`,
    );
  }
  const placed: readonly Piece[] = 'meshes' in subject ? [{ model: subject }] : subject;
  if (placed.length === 0) throw new Error('A capture needs at least one model.');
  if (placed.some(({ model }) => pool.models[model.index] !== model)) {
    throw new Error('A captured model must belong to the pool supplied to create.');
  }
  const pieces = placed.flatMap((piece) => piece.model.meshes.map((mesh) => ({ ...piece, mesh })));
  const counts = pieces.flatMap(({ pose }) => (typeof pose === 'object' ? [pose.length] : []));
  const phaseCount = counts[0] ?? 1;
  if (phaseCount === 0 || counts.some((length) => length !== phaseCount)) {
    throw new Error(
      'Give each capture with a `pose` array the same nonzero phase count. Each entry is one phase.',
    );
  }
  for (const { mesh, pose } of pieces) {
    if (pose === undefined) continue;
    if (!mesh.skinned) throw new Error('A posed capture needs a mesh with joints.');
    const ids = typeof pose === 'object' ? pose : [pose];
    if (ids.some((id) => !options.poses?.has(id)))
      throw new Error('A captured pose must be live in options.poses.');
  }
  const posed = pieces.some((piece) => piece.pose !== undefined);
  const layers = count * count * phaseCount;
  if (layers > root.device.limits.maxTextureArrayLayers) {
    throw new RangeError(
      `The impostor atlas needs ${layers} layers. The device's \`maxTextureArrayLayers\` is ${root.device.limits.maxTextureArrayLayers}. Reduce \`views\` or the number of captured phases.`,
    );
  }
  const levels = Math.log2(size) + 1;
  const atlasSize = [size, size, layers] as const;
  const albedo = root
    .createTexture({ size: atlasSize, format: 'rgba8unorm-srgb', mipLevelCount: levels })
    .$usage('render', 'sampled');
  const normals = root
    .createTexture({ size: atlasSize, format: 'rgba8unorm', mipLevelCount: levels })
    .$usage('render', 'sampled');
  const sampler = root.createSampler({
    magFilter: 'linear',
    minFilter: 'linear',
    mipmapFilter: 'linear',
  });

  const partBuffer = root
    .createBuffer(
      d.arrayOf(PieceData, pieces.length * phaseCount),
      Array.from({ length: phaseCount }, (_, phase) =>
        pieces.map((piece) => {
          const { position = [0, 0, 0], rotation = [0, 0, 0, 1], scale = 1 } = piece;
          const sizes = typeof scale === 'number' ? [scale, scale, scale] : scale;
          const color = piece.color ?? piece.mesh.material.color;
          return {
            position: d.vec3f(...position),
            mesh: piece.mesh.index,
            scale: d.vec3f(sizes[0], sizes[1], sizes[2]),
            rotation: d.vec4f(...rotation),
            color: d.vec3f(...color),
            opacity: piece.mesh.material.opacity,
            pose: (typeof piece.pose === 'object' ? piece.pose[phase] : piece.pose) ?? 0,
            vertices: piece.mesh.vertexCount,
            firstVertex: piece.mesh.baseVertex,
            posed: piece.pose === undefined ? 0 : 1,
          };
        }),
      ).flat(),
    )
    .$usage('storage');
  const subjectBuffer = root.createBuffer(Subject).$usage('storage', 'uniform');
  const card = pool['~card'](SURFACE, () => group, {
    color: [1, 1, 1],
    roughness,
    metallic: 0,
    emission: [0, 0, 0],
    opacity: 1,
  });
  const boxes = pool['~boxes'].as('mutable');
  const pieceList = partBuffer.as('readonly');
  const shaped = subjectBuffer.as('mutable');

  const placedAt = (piece: number, point: d.v3f) => {
    'use gpu';
    const at = pieceList.$[piece];
    return rotate(at.rotation, point * at.scale) + at.position;
  };
  const positionOf = (piece: number, vertex: number) => {
    'use gpu';
    const local = vertexAt(vertex).position;
    if (posed && pieceList.$[piece].posed !== 0) {
      return skinnedPosition(vertex, local, pieceList.$[piece].pose);
    }
    return d.vec3f(local);
  };

  const items = pieces.length * phaseCount;
  const most = Math.max(
    ...pieces.map(({ pose, mesh }) => (pose === undefined ? 8 : mesh.vertexCount)),
  );
  const fitted = root.createBuffer(d.arrayOf(d.atomic(d.u32), 7)).$usage('storage');
  const fitting = fitted.as('mutable');

  /** How many points item `piece` fits the subject to: its posed vertices or its box corners. */
  const countOf = (piece: number) => {
    'use gpu';
    const item = pieceList.$[piece];
    if (posed && item.posed !== 0) return item.vertices;
    return d.u32(8);
  };
  const pointOf = (piece: number, index: number) => {
    'use gpu';
    const item = pieceList.$[piece];
    if (posed && item.posed !== 0) {
      return placedAt(piece, positionOf(piece, item.firstVertex + index));
    }
    const box = boundsOf(item.mesh);
    return placedAt(piece, box.center + box.half * cornerOf(index));
  };
  const centerOf = () => {
    'use gpu';
    const low = d.vec3f(
      unordered(std.atomicLoad(fitting.$[0])),
      unordered(std.atomicLoad(fitting.$[1])),
      unordered(std.atomicLoad(fitting.$[2])),
    );
    const high = d.vec3f(
      unordered(std.atomicLoad(fitting.$[3])),
      unordered(std.atomicLoad(fitting.$[4])),
      unordered(std.atomicLoad(fitting.$[5])),
    );
    return Subject({
      center: (low + high) * 0.5,
      radius: 0,
      half: (high - low) * 0.5,
      views: count,
      phases: phaseCount,
      hemisphere: d.u32(hemisphere),
    });
  };

  const empty = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    for (const axis of tgpu.unroll([0, 1, 2])) {
      std.atomicStore(fitting.$[axis], 0xffffffff);
      std.atomicStore(fitting.$[axis + 3], 0);
    }
    std.atomicStore(fitting.$[6], 0);
  });
  // One thread per point of each piece in each phase: x is the point, y the piece and phase
  const box = tgpu.computeFn({ workgroupSize: [FIT], in: { gid: d.builtin.globalInvocationId } })(({
    gid,
  }) => {
    'use gpu';
    if (gid.y >= items || gid.x >= countOf(gid.y)) return;
    const at = pointOf(gid.y, gid.x);
    for (const axis of tgpu.unroll([0, 1, 2])) {
      std.atomicMin(fitting.$[axis], ordered(at[axis]));
      std.atomicMax(fitting.$[axis + 3], ordered(at[axis]));
    }
  });
  const sphere = tgpu.computeFn({
    workgroupSize: [FIT],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.y >= items || gid.x >= countOf(gid.y)) return;
    // Distances are not negative, so their bits order as the values do
    const reach = std.length(pointOf(gid.y, gid.x) - centerOf().center);
    std.atomicMax(fitting.$[6], std.bitcast(d.f32, d.u32)(reach));
  });
  const enclose = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    const fit = centerOf();
    fit.radius = std.max(std.bitcast(d.u32, d.f32)(std.atomicLoad(fitting.$[6])), 1e-4);
    shaped.$ = Subject(fit);
    // The card's box in the pool, which culling reads
    for (const word of tgpu.unroll([0, 1, 2, 3, 4, 5])) {
      std.atomicStore(boxes.$[card.meshes[0].index * 6 + word], std.atomicLoad(fitting.$[word]));
    }
  });

  // Encode view and piece as `view * pieces + piece` in the instance index
  const vertex = tgpu.vertexFn({
    in: { vertexIndex: d.builtin.vertexIndex, instanceIndex: d.builtin.instanceIndex },
    out: {
      position: d.builtin.position,
      world: d.vec3f,
      normal: d.vec3f,
      uv: d.vec2f,
      uv1: d.vec2f,
      color: d.vec3f,
      opacity: d.f32,
    },
  })(({ vertexIndex, instanceIndex }) => {
    'use gpu';
    const layer = std.intdiv(instanceIndex, d.u32(pieces.length));
    const phase = std.intdiv(layer, subjectShape.$.views * subjectShape.$.views);
    const piece = phase * pieces.length + (instanceIndex % pieces.length);
    const view = layer % (subjectShape.$.views * subjectShape.$.views);
    const cell = d.vec2f(
      d.f32(view % subjectShape.$.views),
      d.f32(std.intdiv(view, subjectShape.$.views)),
    );
    const direction = directionOf(cell);
    const basis = basisOf(direction);
    let local = vertexAt(vertexIndex);
    const at = pieceList.$[piece];
    if (posed && at.posed !== 0) local = skinned(vertexIndex, local, at.pose);
    const world = placedAt(piece, local.position);
    const seen = inView(world - subjectShape.$.center, direction, basis, subjectShape.$.radius);

    return {
      position: d.vec4f(seen.xy * d.vec2f(2, -2) + d.vec2f(-1, 1), seen.z, 1),
      world,
      normal: rotate(at.rotation, local.normal / at.scale),
      uv: local.uv,
      uv1: uv1At(vertexIndex),
      color: at.color,
      opacity: at.opacity,
    };
  });

  const fragment = tgpu.fragmentFn({
    in: {
      position: d.builtin.position,
      front: d.builtin.frontFacing,
      world: d.vec3f,
      normal: d.vec3f,
      uv: d.vec2f,
      uv1: d.vec2f,
      color: d.vec3f,
      opacity: d.f32,
    },
    out: { albedo: d.vec4f, normal: d.vec4f },
  })(({ position, front, world, normal, uv, uv1, color, opacity }) => {
    'use gpu';
    if (cutting.$) {
      if (masked(uv, uv1, opacity)) std.discard();
    }
    // Light back faces from their visible side
    let outward = std.normalize(normal);
    if (twoSided.$) {
      if (!front) outward = outward * -1;
    }
    const facing = mappedNormal(outward, world, uv, uv1);
    const point = Point({ position: world, normal: facing, view: facing, uv, uv1 });
    return {
      albedo: d.vec4f(textured(matte(color), point).color, 1),
      normal: d.vec4f(facing * 0.5 + 0.5, position.z),
    };
  });

  const group = root.createBindGroup(atlasLayout, {
    albedo,
    normals,
    filtering: sampler,
    subject: subjectBuffer,
  });

  let source = root.pipe(pool.inject());
  if (options.poses) source = source.pipe(options.poses.inject());
  const configured = source.with(subjectShape, subjectBuffer.as('readonly'));
  const fitters = [
    source.createComputePipeline({ compute: empty }),
    source.createComputePipeline({ compute: box }),
    source.createComputePipeline({ compute: sphere }),
    source.createComputePipeline({ compute: enclose }),
  ];
  const across = [Math.ceil(most / FIT), items] as const;

  const looks = new Map<string, TgpuRenderPipeline>();
  const capturing = pieces.map(({ mesh }) => {
    const key = `${mesh.doubleSided} ${mesh.masked}`;
    let made = looks.get(key);
    if (!made) {
      made = configured
        .with(twoSided, mesh.doubleSided)
        .with(cutting, mesh.masked)
        .createRenderPipeline({
          vertex,
          fragment,
          targets: { albedo: { format: 'rgba8unorm-srgb' }, normal: { format: 'rgba8unorm' } },
          primitive: { cullMode: mesh.doubleSided ? 'none' : 'back' },
          depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
          multisample: { count: MSAA },
        });
      looks.set(key, made);
    }
    return made;
  });

  const target = (format: GPUTextureFormat) =>
    root.createTexture({ size: [size, size], format, sampleCount: MSAA }).$usage('render');
  const albedoSamples = target('rgba8unorm-srgb');
  const normalSamples = target('rgba8unorm');
  const depthSamples = target('depth24plus');
  const albedoTarget = albedoSamples.createView('render');
  const normalTarget = normalSamples.createView('render');
  const depthTarget = depthSamples.createView('render');

  const atlases = [albedo, normals];
  const resolves = atlases.map((texture) =>
    Array.from({ length: layers }, (_, layer) => texture.createView('render', oneLayer(layer))),
  );
  const mipmapping = atlases.map((texture) =>
    mipmaps.create(root, { output: texture }, { combine: mipmaps.mean }),
  );

  const record = (into: Frame | TgpuCommandEncoder) => {
    const encoder = encoderOf(into);
    const compute = encoder.beginComputePass();
    const [emptying, boxing, reaching, enclosing] = fitters;
    compute.setPipeline(emptying);
    compute.dispatchWorkgroups(1);
    compute.setPipeline(boxing);
    compute.dispatchWorkgroups(...across);
    compute.setPipeline(reaching);
    compute.dispatchWorkgroups(...across);
    compute.setPipeline(enclosing);
    compute.dispatchWorkgroups(1);
    compute.end();
    for (let layer = 0; layer < layers; layer++) {
      const pass = encoder.beginRenderPass({
        // Match fragment output order, with colour before normal and depth
        colorAttachments: [
          {
            view: albedoTarget,
            resolveTarget: resolves[0][layer],
            clearValue: [0, 0, 0, 0],
            loadOp: 'clear',
            storeOp: 'discard',
          },
          {
            view: normalTarget,
            resolveTarget: resolves[1][layer],
            clearValue: [0, 0, 0, 0],
            loadOp: 'clear',
            storeOp: 'discard',
          },
        ],
        depthStencilAttachment: {
          view: depthTarget,
          depthClearValue: 1,
          depthLoadOp: 'clear',
          depthStoreOp: 'discard',
        },
      });
      pass.setIndexBuffer(pool.indices, 'uint32');
      for (const [index, { mesh }] of pieces.entries()) {
        pass.setPipeline(capturing[index]);
        pass.setBindGroup(pool.texturesOf(mesh.index));
        pass.drawIndexed(
          mesh.indexCount,
          1,
          mesh.firstIndex,
          mesh.baseVertex,
          layer * pieces.length + index,
        );
      }
      pass.end();
    }

    for (const each of mipmapping) each.record(encoder);
  };

  const destroy = () => {
    for (const texture of [albedo, normals, albedoSamples, normalSamples, depthSamples]) {
      texture.destroy();
    }
    partBuffer.destroy();
    subjectBuffer.destroy();
    fitted.destroy();
  };

  return {
    model: card,
    initAsync: (compile = pipelines.compile) =>
      compile([...fitters, ...looks.values(), ...mipmapping]),
    views: count,
    size,
    phases: phaseCount,
    record,

    destroy,
    [Symbol.dispose]: destroy,
  };
}
