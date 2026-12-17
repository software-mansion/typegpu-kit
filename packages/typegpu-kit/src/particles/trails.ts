import type { View } from '../cameras.ts';
import type { List } from '../table.ts';
import type { Draws } from '../lists.ts';
import { encoderOf, type Frame } from '../frames.ts';
import { byStage, checkStorage, type Inject } from '../inject.ts';
import * as lines from '../render/lines.ts';
import {
  d,
  std,
  tgpu,
  type StorageFlag,
  type TgpuBuffer,
  type TgpuCommandEncoder,
  type TgpuRoot,
  type TgpuUniform,
} from 'typegpu';

/** This schema describes a trail point passed to `width` and `shade`. */
export const Sample = d.struct({
  /** Holds a point on the trail centre line in world space. */
  position: d.vec3f,
  /** Identifies the trail from 0 to `capacity - 1`. */
  trail: d.u32,
  /**
   * Measures distance along stored points from 0 at the newest to 1 at the oldest point of a
   * full trail, `length - 1` points behind.
   */
  along: d.f32,
});

/** This type describes a trail point in shaders. */
export type Sample = d.InferGPU<typeof Sample>;

/** This schema holds the next point slot and the number of stored points in a trail ring. */
export const Ring = d.struct({ next: d.u32, count: d.u32 });

export const Settings = d.struct({
  /** Sets linear colour and opacity for the default `shade` function. */
  color: d.vec4f,
  /**
   * Sets width at the newest point in world units for the default `width` function. It tapers to
   * zero at the oldest point.
   */
  width: d.f32,
});

/** These defaults set white colour and a width of 0.1 world units. */
export const defaults: d.Infer<typeof Settings> = {
  color: d.vec4f(1, 1, 1, 1),
  width: 0.1,
};

/**
 * This type accepts a join or cap from `@typegpu/kit/geometry`, or a custom function with the same
 * signature.
 */
export type Join = lines.Join;

export interface HistoryOptions {
  /** Sets the number of trails to an integer of at least 1. */
  readonly capacity: number;
  /**
   * Sets the number of points per trail to an integer of at least 2. Pushing beyond this count
   * drops the oldest point.
   */
  readonly length: number;
}

export interface Options extends HistoryOptions {
  /** Overrides the pass camera. Default none. */
  readonly camera?: View;
  /**
   * Returns a point by source slot and distance from the head. Default the stored point.
   * @gpu
   */
  readonly point?: (trail: number, k: number) => d.v3f;
  /** Sets the drawing pipeline label. Default `trails`. */
  readonly label?: string;
  /**
   * Selects `add` for light, `over` for smoke or ink, or a custom blend state. Default `add`.
   */
  readonly blend?: Exclude<lines.Blend, 'opaque'>;
  /**
   * Returns the trail width in world units at a point. Default `settings.width` at the newest
   * point, tapering with `along` to 0 at the oldest point of a full trail.
   * @gpu
   */
  readonly width?: (point: Sample) => number;
  /**
   * Returns premultiplied fragment colour. `across` ranges from -1 to 1 across the width. The
   * drawing multiplies it by how much of the pixel the trail covers. Default `settings.color`,
   * with soft edges and a fade towards the oldest point.
   * @gpu
   */
  readonly shade?: (point: Sample, across: number) => d.v4f;
  /**
   * Returns where a trail's newest end is drawn, in place of its newest point, such as where a
   * particle system draws the particle that pushes it: `sparks.drawnAt`. The trail then stays on an object drawn
   * between the steps that push it. Default the newest point.
   * @gpu
   */
  readonly head?: (trail: number) => d.v3f;
  /** Selects the join at a point, such as `lines.joins.miter`. Default round. @gpu */
  readonly join?: Join;
  /** Selects the cap at the newest end, such as `lines.caps.arrow`. Default round. @gpu */
  readonly startCap?: Join;
  /** Selects the cap at the oldest end. Default round. @gpu */
  readonly endCap?: Join;
  /**
   * Sets initial colour and width for the default callbacks. Default `defaults`, with white
   * colour and width 0.1.
   */
  readonly settings?: Partial<d.InferInput<typeof Settings>>;
}

export type RibbonOptions = Omit<Options, keyof HistoryOptions> &
  (
    | {
        /** Selects source slots in list order. Default none, which requires `draws`. */
        readonly list: List;
        readonly draws?: never;
      }
    | {
        /** Selects source slots with an indirect draw. Default none, which requires `list`. */
        readonly draws: Draws;
        readonly list?: never;
      }
  ) & { readonly rows?: never };

export interface Ribbon extends Disposable {
  /**
   * Holds settings for the default `width` and `shade` functions. Use `patch` to upload only the
   * fields you supply.
   */
  readonly settings: TgpuUniform<typeof Settings>;
  /**
   * Draws trails with at least two points, newest first, as `lines` when added to a pass
   * description. It tests depth without writing it.
   */
  readonly drawing: lines.Lines['drawing'];
  /** Releases the ribbon geometry. */
  destroy(): void;
}

export interface Trails extends Paths, Ribbon {}

export interface Paths extends Disposable {
  readonly root: TgpuRoot;
  /** Reports the number of trails, from the `capacity` option. */
  readonly capacity: number;
  /** Reports the points each trail holds, from the `length` option. */
  readonly length: number;
  /** Fills the trail accessors with this set's buffers, as their defaults do. */
  inject(): Inject;
  /**
   * Pushes a point to the newest end from a shader. Once the trail holds `length` points, it drops the oldest. Only one thread may push a given
   * trail per dispatch; concurrent pushes race.
   */
  readonly push: (trail: number, position: d.v3f) => void;
  /**
   * Empties a trail in a shader, as `write(trail, [])` does on the CPU. Use it before pushing a respawned object at its new position. It counts as
   * a push for dispatch concurrency; a later push in the same thread follows it.
   */
  readonly reset: (trail: number) => void;
  /** Returns point `k`, counting back from the newest. `k` must be below `held(trail)`. */
  readonly pointAt: (trail: number, k: number) => d.v3f;
  /** Returns the stored point count, up to `length`. */
  readonly held: (trail: number) => number;
  /** Holds each trail ring in `length` slots starting at `trail * length`. */
  readonly points: TgpuBuffer<d.WgslArray<d.Vec3f>> & StorageFlag;
  /** Holds the next slot and point count for each trail. */
  readonly rings: TgpuBuffer<d.WgslArray<typeof Ring>> & StorageFlag;
  /**
   * Writes x, y and z coordinates from oldest to newest, keeping only the newest `length`
   * points. Use `write(trail, [])` to empty a trail. Queue writes run before frame commands, so
   * kernel pushes in that frame follow these points.
   */
  write(trail: number, positions: ArrayLike<number>): void;
  /** Empties every trail, recorded into `target`, a frame or an encoder. */
  clear(target: Frame | TgpuCommandEncoder): void;
  /** Destroys the point and ring buffers only. */
  destroy(): void;
}

const checked = (where: string, name: string, value: number, least: number) => {
  if (!Number.isInteger(value) || value < least) {
    throw new RangeError(
      `${where} requires \`${name}\` to be an integer of at least ${least}. Received ${value}.`,
    );
  }
};

/**
 * Allocates the point and ring buffers, shared by any number of ribbons.
 *
 * @returns a history you push points into and destroy
 */
export function history(root: TgpuRoot, options: HistoryOptions): Paths {
  return makeHistory(root, options, 'trails.history');
}

function makeHistory(root: TgpuRoot, options: HistoryOptions, where: string): Paths {
  const { capacity, length } = options;
  checked(where, 'capacity', capacity, 1);
  checked(where, 'length', length, 2);

  const Points = d.arrayOf(d.vec3f, capacity * length);
  checkStorage(root, where, 'the trail points', d.sizeOf(Points));
  const pointsBuffer = root.createBuffer(Points).$usage('storage');
  const ringsBuffer = root.createBuffer(d.arrayOf(Ring, capacity)).$usage('storage');

  // Per-set accessors filled with its own buffers, so one kernel can push to several trail sets
  const pointRows = byStage(pointsBuffer);
  const ringRows = byStage(ringsBuffer);
  const points = tgpu.accessor(d.arrayOf(d.vec3f), pointRows);
  const rings = tgpu.accessor(d.arrayOf(Ring), ringRows);
  const inject: Inject = (cfg) => cfg.with(points, pointRows).with(rings, ringRows);

  const held = (trail: number) => {
    'use gpu';
    return rings.$[trail].count;
  };

  const pointAt = (trail: number, k: number) => {
    'use gpu';
    const next = rings.$[trail].next;
    return d.vec3f(points.$[d.u32(trail) * length + ((next + length - 1 - d.u32(k)) % length)]);
  };

  const push = (trail: number, position: d.v3f) => {
    'use gpu';
    if (trail >= capacity) return;

    const ring = Ring(rings.$[trail]);
    points.$[d.u32(trail) * length + ring.next] = d.vec3f(position);
    rings.$[trail] = Ring({
      next: (ring.next + 1) % length,
      count: std.min(ring.count + 1, d.u32(length)),
    });
  };

  const reset = (trail: number) => {
    'use gpu';
    if (trail >= capacity) return;
    rings.$[trail] = Ring();
  };

  const queue = root.device.queue;
  const pointsGpu = root.unwrap(pointsBuffer);
  const ringsGpu = root.unwrap(ringsBuffer);
  let staging: Float32Array | undefined;
  const ring = new Uint32Array(2);

  const destroy = () => {
    pointsBuffer.destroy();
    ringsBuffer.destroy();
  };

  return {
    capacity,
    length,
    inject: () => inject,
    push,
    reset,
    pointAt,
    held,
    root,
    points: pointsBuffer,
    rings: ringsBuffer,

    write(trail, positions) {
      if (!Number.isInteger(trail) || trail < 0 || trail >= capacity) {
        throw new RangeError(`The trails have no trail ${trail}; there are ${capacity}.`);
      }

      const given = Math.floor(positions.length / 3);
      const kept = Math.min(given, length);
      const first = given - kept;
      const staged = (staging ??= new Float32Array(length * 4));

      for (let i = 0; i < kept; i++) {
        const from = (first + i) * 3;
        staged[i * 4] = positions[from];
        staged[i * 4 + 1] = positions[from + 1];
        staged[i * 4 + 2] = positions[from + 2];
      }

      if (kept > 0) queue.writeBuffer(pointsGpu, trail * length * 16, staged.buffer, 0, kept * 16);

      ring[0] = kept % length;
      ring[1] = kept;
      queue.writeBuffer(ringsGpu, trail * 8, ring.buffer, 0, 8);
    },

    clear: (target) => ringsBuffer.clear(encoderOf(target)),

    destroy,
    [Symbol.dispose]: destroy,
  };
}

function makeRibbon(
  source: Paths,
  options: Omit<Options, keyof HistoryOptions>,
  selection?: lines.Options['selection'],
): Ribbon {
  const { root, capacity, length, held } = source;
  const pointAt = options.point ?? source.pointAt;
  const inject = source.inject();
  const segments = length - 1;
  const { blend = 'add', camera } = options;
  const settings = root.createUniform(Settings, { ...defaults, ...options.settings });
  const taper = (point: Sample) => {
    'use gpu';
    return settings.$.width * (1 - point.along);
  };

  const glow = (point: Sample, across: number) => {
    'use gpu';
    const alpha = settings.$.color.w * (1 - across * across) * (1 - point.along);
    return d.vec4f(settings.$.color.xyz * alpha, alpha);
  };

  const width = options.width ?? taper;
  const shade = options.shade ?? glow;

  const { head } = options;
  const sampleAt = (trail: number, k: number) => {
    'use gpu';
    let position = pointAt(trail, k);
    if (head !== undefined && k === 0) position = head(trail);
    return Sample({ position, trail: d.u32(trail), along: d.f32(k) / segments });
  };

  const pointOf = (trail: number, k: number) => {
    'use gpu';
    const sample = sampleAt(trail, k);
    return lines.ControlPoint({
      position: sample.position,
      width: width(sample),
      color: d.vec4f(1),
      along: sample.along,
    });
  };

  const shown = (fragment: lines.Fragment) => {
    'use gpu';
    const point = Sample({
      position: fragment.position,
      trail: fragment.line,
      along: fragment.along,
    });
    return shade(point, fragment.across) * fragment.coverage;
  };

  const { join, startCap, endCap } = options;
  const paths = lines.create(root, {
    ...(selection && { selection }),
    ...(camera && { camera }),
    capacity,
    length,
    point: tgpu.fn(pointOf).pipe(inject),
    count: tgpu.fn(held).pipe(inject),
    shade: tgpu.fn(shown).pipe(inject),
    blend,
    label: options.label ?? 'trails',
    ...(join && { join }),
    ...(startCap && { startCap }),
    ...(endCap && { endCap }),
  });

  return {
    settings,
    drawing: paths.drawing,
    destroy: paths.destroy,
    [Symbol.dispose]: paths.destroy,
  };
}

/**
 * Returns the indirect indexed draw shape for a ribbon over `source`, for `lists.create`'s `draws`.
 *
 * @param source the trail paths whose `length` sets the ribbon index count
 * @returns an indexed draw descriptor for `lists.create`
 */
export function drawOf(source: Pick<Paths, 'length'>): { readonly indexCount: number } {
  return { indexCount: 48 * (source.length - 1) };
}

/**
 * Draws a subset of trails as one indexed instance per trail. Pass `trails.drawOf(source)` to
 * `lists.create`'s `draws` for indirect selection.
 *
 * @param source the trail paths holding each trail's points
 * @returns a ribbon drawing with settings you can patch. Destroy the ribbon after use
 */
export function ribbon(source: Paths, options: RibbonOptions): Ribbon {
  if ('rows' in options || !!options.list === !!options.draws)
    throw new Error('trails.ribbon needs exactly one of list or draws.');
  return makeRibbon(
    source,
    options,
    options.draws ? { draws: options.draws } : { list: options.list },
  );
}

/**
 * Creates trails as rings of recent points, pushed by kernels or written on the CPU, and draws
 * them as `lines`. Throws unless `capacity` is an integer of at least 1 and `length` is an integer
 * of at least 2.
 *
 * @injects member `push`, `reset`, `pointAt` and `held`, which read its own buffers in any
 * pipeline
 * @binds 2 storage: `push` or `pointAt`, the points and the rings
 * @binds 1 storage: `held` or `reset` alone, the rings
 * @binds 2 storage, 2 uniform: `drawing`, the points and the rings, the settings and
 * `passes.viewport`
 * @binds 1 storage: indirect selection reads slots
 * @binds 2 storage: selection by scan list reads slots and count
 * @owns 3 buffers, a lines: the points, the rings and the settings, and the lines that draw them
 * @records `drawing`, added to passes, after the passes that push; `clear` whenever you like.
 * @param options.width a `'use gpu'` function; it and `shade` carry the fills of what they read,
 * such as `tgpu.fn(swell).pipe(noise.inject())`. The ribbons face the camera of the pass
 * description they are drawn in, which `width` and `shade` read too
 * @returns a set of trails you destroy
 */
export function create(root: TgpuRoot, options: Options): Trails {
  const source = makeHistory(root, options, 'trails.create');
  const paths = makeRibbon(source, options);
  const destroy = () => {
    paths.destroy();
    source.destroy();
  };
  return { ...source, ...paths, destroy, [Symbol.dispose]: destroy };
}
