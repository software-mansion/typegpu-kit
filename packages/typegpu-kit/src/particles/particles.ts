import * as cameras from '../cameras.ts';
import { encoderOf, uploadGuard, type Frame } from '../frames.ts';
import * as lists from '../lists.ts';
import * as history from '../history.ts';
import * as passes from '../passes.ts';
import * as pipelines from '../pipelines.ts';
import * as sorter from '../sorter.ts';
import { byStage, checkDispatch, checkStorage } from '../inject.ts';
import * as rows from '../rows.ts';
import { randf } from '@typegpu/noise';
import {
  d,
  std,
  tgpu,
  type IndirectFlag,
  type StorageFlag,
  type TgpuBuffer,
  type TgpuCommandEncoder,
  type TgpuComputePass,
  type TgpuRoot,
  type TgpuUniform,
} from 'typegpu';

const fields = {
  position: d.vec3f,
  /** Holds particle age in seconds. */
  age: d.f32,
  velocity: d.vec3f,
  /** Sets lifetime in seconds. A particle is alive while `age < life`. */
  life: d.f32,
  /** Holds linear colour with opacity in `w`. */
  color: d.vec4f,
  /** Sets the particle width in world units. */
  size: d.f32,
  /** Holds a random value in [0, 1), fixed at birth, for variation in `update` and `shade`. */
  seed: d.f32,
};

type Fields = typeof fields;

export const Particle = d.struct(fields);

/** This type describes a particle in shaders. */
export type Particle = d.InferGPU<typeof Particle>;

/** This type accepts `Particle` or a particle struct with custom fields from `schema`. */
// oxlint-disable-next-line typescript/no-explicit-any -- matches a struct with any fields beside a particle's
export type Schema = d.WgslStruct<Fields & Record<string, any>>;

type Own<S extends Schema> = Omit<S['propTypes'], keyof Fields>;

/** A particle of the schema in shaders. */
type Of<S extends Schema> = d.InferGPU<S>;

/**
 * Defines a particle struct with custom fields after the built-in fields. Supply it as
 * `particle` to `create`; callbacks, `emit` and `particle(i)` then use this struct. Throws if a
 * custom field duplicates a built-in field.
 *
 * @param name a label for the struct in WGSL
 * @param own the fields of its own, as `d.struct` takes them
 * @returns the particle's struct, for `create` and for shaders that build one to `emit`
 */
export function schema<F extends Record<string, d.AnyWgslData>>(
  name: string,
  own: F & { readonly [K in keyof Fields]?: 'is a field every particle has' },
): d.WgslStruct<Fields & F> {
  for (const key of Object.keys(own)) {
    if (Object.hasOwn(fields, key)) {
      throw new Error(`'${key}' is a built-in particle field. Choose another name.`);
    }
  }
  return d.struct({ ...fields, ...(own as F) }).$name(name);
}

export const Settings = d.struct({
  /** Sets acceleration in world units per second squared. */
  gravity: d.vec3f,
  /** Sets velocity decay per second. The fraction remaining after one second is e^-drag. */
  drag: d.f32,
});

/**
 * These defaults set gravity to `[0, -9.8, 0]` metres per second squared and drag to 1. Drag
 * retains about 37% of speed after one second.
 */
export const defaults: d.Infer<typeof Settings> = {
  gravity: d.vec3f(0, -9.8, 0),
  drag: 1,
};

/** This burst queues particles on the CPU for the next GPU `spawn` call. */
export interface Burst<S extends Schema = typeof Particle> {
  /**
   * Sets the burst count. All bursts queued before the same `spawn` share the system capacity.
   */
  readonly count: number;
  /** Sets the centre of the starting box. */
  readonly position: readonly [number, number, number];
  /** Sets half the starting box size along each axis. Default none, which starts at a point. */
  readonly area?: readonly [number, number, number];
  /** Sets initial velocity before `scatter`. Default none, which starts at rest. */
  readonly velocity?: readonly [number, number, number];
  /**
   * Adds a random velocity up to this speed in any direction, or up to a speed along each axis,
   * such as `[2, 2, 0]` in a flat scene or `[4, 0, 4]` for a ring of dust. Default 0.
   */
  readonly scatter?: number | readonly [number, number, number];
  /** Sets linear colour and opacity. Default white. */
  readonly color?: readonly [number, number, number, number];
  /** Sets quad width in world units. Default 0.1. */
  readonly size?: number;
  /** Sets particle lifetime in seconds. Default 1. */
  readonly life?: number;
  /** Sets random variation in lifetime and size as a fraction. Default 0.25. */
  readonly variance?: number;
  /**
   * Starts particles at random ages within their lifetimes so a burst does not fade and die at
   * once. Default false.
   */
  readonly aged?: boolean;
  /** Sets custom particle fields to the same values across the burst. Default zero. */
  readonly fields?: { readonly [K in keyof Own<S>]?: d.InferInput<Own<S>[K]> };
}

/** This stream emits a steady number of particles a second, from `system.stream`. */
export interface Stream {
  /**
   * Sets particles a second, 0 or more. Each `step` owes `rate` times the step's length, and each
   * `spawn` queues the whole particles owed, carrying the fraction, spread over the time and the
   * way the burst's `position` moved since the last. Set it to 0 to pause the stream, and in the
   * frame you move it somewhere else at once.
   */
  rate: number;
  /** Ends the stream. The system forgets it and its particles live on. */
  end(): void;
}

/** Draws one particle, for the `draws` of a list that `sprites` draws. */
export const QUAD = { vertexCount: 4 } as const satisfies lists.VertexDraw;

/**
 * This schema describes a particle quad corner with clip position, world position, local
 * coordinates and pool slot.
 */
export const Corner = d.struct({
  /** Holds the corner position in clip space. */
  position: d.vec4f,
  /** Holds the world position returned by `place`. */
  world: d.vec3f,
  /** Holds local coordinates from -1 to 1 across the quad. */
  local: d.vec2f,
  slot: d.u32,
});

/** This type describes a corner in shaders, and a pixel of the quad in `shade`. */
export type Corner = d.InferGPU<typeof Corner>;

export interface Options<S extends Schema = typeof Particle> {
  /**
   * Limits the number of particles alive at once. Each emitted particle takes the next ring
   * slot.
   */
  readonly capacity: number;
  /** Selects a particle struct with custom fields from `schema`. Default `Particle`. */
  readonly particle?: S;
  /** Overrides the pass camera and supplies a camera to simulation callbacks. Default none. */
  readonly camera?: cameras.View;
  /** Sets the drawing pipeline label. Default `particles`. */
  readonly label?: string;
  /**
   * Sets the length of a step in seconds, such as a fixed-step clock's `sim.step`. Each `step`
   * advances by it.
   */
  readonly step: number;
  /**
   * Selects `add` for sparks and glow, `over` for dust, or a custom blend state. Default `add`.
   */
  readonly blend?: 'add' | 'over' | GPUBlendState;
  /** Limits bursts queued for one `spawn`. Default 64. */
  readonly bursts?: number;
  /**
   * Draws a number in [0, 1) to seed each burst's particles. Default `Math.random`.
   * @cpu
   */
  readonly random?: () => number;
  /**
   * Updates every live particle at the start of each step, including its first, before gravity,
   * drag and motion. `dt` is the step duration in seconds. Use the slot for related data, such as
   * pushing a trail point. Return the particle to keep, or set `life` to 0 to end it. The step
   * kernel binds 1 storage buffer, the pool, so `update` and `died` share the other 7 of a stage.
   * Default none, which leaves it unchanged.
   * @gpu
   */
  readonly update?: (particle: NoInfer<Of<S>>, dt: number, slot: number) => NoInfer<Of<S>>;
  /**
   * Initializes a particle and its slot when a burst or `emit` creates it. Return the particle
   * to keep. Use the slot to initialize related data, such as resetting a trail. The spawn kernel
   * binds 3 storage buffers, the pool, its ring counter and the burst queue, so `born` has 5, and
   * it runs in every kernel that calls `emit` too. Default none, which keeps the emitted values.
   * @gpu
   */
  readonly born?: (particle: NoInfer<Of<S>>, slot: number) => NoInfer<Of<S>>;
  /**
   * Returns a quad corner in world space from `corner` coordinates in [-1, 1]. The particle
   * position includes the drawing offset along velocity. The preset reads the pool and live slots in the vertex stage and the pool in the fragment stage. Default `facing`,
   * which makes a camera-facing square of width `size`.
   * @gpu
   */
  readonly place?: (particle: NoInfer<Of<S>>, corner: d.v2f) => d.v3f;
  /**
   * Returns premultiplied colour for a quad fragment at `local` coordinates in [-1, 1]. `pixel`
   * holds its `world` point, and its place on the target in `position.xy`. It can read 7 more
   * storage buffers. Default `softDisc`.
   * @gpu
   */
  readonly shade?: (particle: NoInfer<Of<S>>, local: d.v2f, pixel: Corner) => d.v4f;
  /**
   * Runs after a step ends a particle lifetime, with the particle and its slot. It can emit into
   * another system with that system's `emit`. It does not
   * run for live particles overwritten by the ring, particles born dead or particles ended by
   * `clear`. A system it emits into binds 2 storage buffers in the step, its pool and ring
   * counter. Default none.
   * @gpu
   */
  readonly died?: (particle: NoInfer<Of<S>>, slot: number) => void;
  /**
   * Sets initial gravity and drag over `defaults`. Set both to zero when `update` controls
   * motion. Default `defaults`.
   */
  readonly settings?: Partial<d.InferInput<typeof Settings>>;
  /**
   * Returns a key for each live particle at its drawn position, compared as `f32`. Quads draw in
   * ascending key order, reading the system's camera through `cameras.current`. Default none.
   * @gpu
   */
  readonly order?: (particle: NoInfer<Of<S>>) => number;
}

/**
 * The members every particle system has, whatever its schema: its slots, recording and drawing.
 * A parameter typed `particles.System` takes a system of any schema.
 */
export interface System extends Disposable {
  /** Reports the number of ring slots, from the `capacity` option. */
  readonly capacity: number;
  /** Returns whether slot `i` is alive, in any shader. */
  readonly alive: (i: number) => boolean;
  /** Returns the live particles, for `rows.each`, lists, a grid or a picker. */
  live(): rows.Slots;
  /**
   * Returns where the drawing places slot `i` this frame: its position moved along its velocity
   * by the `ahead` of the last `compact`.
   */
  readonly drawnAt: (i: number) => d.v3f;
  /**
   * Holds gravity and drag from `defaults` and the `settings` option. Use `patch` to upload only
   * the fields you supply.
   */
  readonly settings: TgpuUniform<typeof Settings>;
  /**
   * Holds the indirect draw record written by `compact` and read by `draw`. Word 1 is the live
   * count from the last `compact`; copy it with a readback to display it.
   */
  readonly args: TgpuBuffer<d.WgslArray<d.U32>> & IndirectFlag & StorageFlag;
  /**
   * Lists the live particles since the last `compact`, for trails, other drawings and kernels that
   * reuse it.
   */
  readonly listed: lists.Draws<typeof QUAD>;
  /** Compiles the spawn, step and compaction pipelines. Calling it is optional. */
  initAsync(compile?: pipelines.Compile): Promise<void>;
  /**
   * Uploads queued bursts once per encoder. A discarded batch leaves the bursts queued.
   * Bursts added after this call wait for the next batch.
   */
  spawn(pass: TgpuComputePass, frame: Frame): void;
  /** Advances every live particle by one fixed step. */
  step(pass: TgpuComputePass): void;
  /**
   * Lists live particles for drawing. Record this once per frame after simulation steps. Drawing
   * moves each particle `ahead` seconds along its velocity, such as a fixed-step clock's
   * `sim.ahead`, so motion follows the display rate between steps.
   */
  compact(pass: TgpuComputePass, ahead: number): void;
  /**
   * Provides the particle drawing for passes, as in `scene.add(system.drawing)`. It supplies
   * colour, world position and corner data to outputs, tests depth without writing it and draws
   * the list from the last `compact`. The pass's `initAsync` also compiles system kernels.
   */
  readonly drawing: passes.Drawing<d.Infer<typeof Corner>>;
  /** Ends every particle, recorded into `target`, a frame or an encoder. */
  clear(target: Frame | TgpuCommandEncoder): void;
  /** Destroys the pool, its counter, the burst queue and the live lists. */
  destroy(): void;
}

/** The options of a system's look, from the `Options` of the same names. */
export type SpriteOptions<S extends Schema = typeof Particle> = Pick<
  Options<S>,
  'camera' | 'blend' | 'place' | 'shade' | 'label'
> & {
  /** Draws the particles of a list whose draw is `QUAD`. Default the system's own. */
  readonly draws?: lists.Draws<typeof QUAD>;
};

/** A particle system of schema `S`, with the members that read and write its particles. */
export interface Particles<S extends Schema = typeof Particle> extends System {
  /**
   * Reads the particle in slot `i`, which must be below `capacity`.
   */
  readonly particle: (i: number) => Of<S>;
  /** Reads the particle in slot `i` where the drawing places it. */
  readonly drawnParticle: (i: number) => Of<S>;
  /**
   * Emits a particle from any compute shader. It takes the next ring slot, overwriting the particle emitted `capacity` emissions earlier even if
   * that particle is alive.
   */
  readonly emit: (particle: Of<S>) => void;
  /** Stores every particle, one per ring slot. */
  readonly pool: TgpuBuffer<d.WgslArray<S>> & StorageFlag;
  /**
   * Queues a burst for the next `spawn`, trimming it to the remaining capacity. Returns false if
   * the queue is full or queued bursts fill capacity. Throws for a
   * `NaN` count.
   */
  burst(burst: Burst<S>): boolean;
  /**
   * Emits `rate` particles a second from `burst`, which the system keeps and reads at each `spawn`,
   * so changes to its fields between frames take effect. The steps owe the particles and the next
   * `spawn` queues them, so those a frame's steps owe spawn in the next frame. Throws unless `rate`
   * is 0 or more.
   *
   * @returns the stream, whose `rate` you set
   */
  stream(rate: number, burst: Omit<Burst<S>, 'count'>): Stream;
}

/** Shades a round blob that fades towards its edge and over its lifetime. */
export const softDisc = (particle: Particle, local: d.v2f) => {
  'use gpu';
  const edge = std.saturate(1 - std.length(local));
  const alpha = particle.color.w * edge * edge * (1 - particle.age / particle.life);

  return d.vec4f(particle.color.xyz * alpha, alpha);
};

/**
 * Shades a glowing particle, such as an ember or a spark: a bright core with a soft halo, fading
 * with its age. It adds light with an alpha of 0, so it hides nothing behind it under `over` as
 * under `add`.
 */
export const glowingDisc = (particle: Particle, local: d.v2f) => {
  'use gpu';
  const radius = std.length(local);
  const core = 1 - std.smoothstep(0.3, 0.7, radius);
  const halo = std.saturate(1 - radius) * 0.25;
  const left = std.saturate(1 - particle.age / particle.life);
  return d.vec4f(particle.color.xyz * (particle.color.w * (core + halo) * left * left), 0);
};

/**
 * Makes a `shade` that fades another where the quad nears the scene, so smoke cuts no hard line
 * into the ground. Draw it in a pass with the scene's depth in `shared`, which tests that depth
 * with `depthReadOnly`.
 *
 * @param depth the scene's sampled depth, one layer the size of the pass's targets, such as
 * `screen.depth`
 * @param shade the look to fade
 * @param reach how far in front of the scene the fade starts, as a share of the particle's `size`
 * @returns a `'use gpu'` function that shades a particle
 */
export function soft<P extends Particle = Particle>(
  depth: { readonly $: d.textureDepth2d },
  shade: (particle: P, local: d.v2f, pixel: Corner) => d.v4f = softDisc,
  reach = 0.5,
) {
  return (particle: P, local: d.v2f, pixel: Corner) => {
    'use gpu';
    const view = cameras.current.$;
    const z = std.textureLoad(depth.$, d.vec2i(pixel.position.xy), 0);
    let fade = d.f32(1);
    // An infinite far plane puts empty sky at an infinite distance
    if (z !== cameras.farDepth()) {
      const own = std.dot(pixel.world - view.position, cameras.forwardOf(view));
      fade = std.saturate((cameras.distanceOf(view, z) - own) / (reach * particle.size));
    }
    if (fade <= 0) std.discard();
    return shade(particle, local, pixel) * fade;
  };
}

/**
 * Places a corner on a camera-facing square of width `size`. This is the default `place`
 * function. The calling pipeline must fill `cameras.current`.
 */
export const facing = (particle: Particle, corner: d.v2f) => {
  'use gpu';
  const across = cameras.current.$.right * corner.x + cameras.current.$.up * corner.y;
  return particle.position + across * (particle.size * 0.5);
};

/**
 * Makes a `place` for sparks, rain and other fast particles, which stretches the quad of width
 * `size` along the velocity by the distance the particle moves in `seconds`, as an exposure would.
 * A particle at rest, or flying at the eye, keeps the square of `facing`.
 *
 * @param seconds the exposure, such as `1 / 30`
 * @returns a `'use gpu'` function that places a corner
 */
export const streak = (seconds: number) => (particle: Particle, corner: d.v2f) => {
  'use gpu';
  const eye = cameras.towards(cameras.current.$, particle.position);
  const path = particle.velocity * seconds;
  const seen = path - eye * std.dot(path, eye);
  const length = std.length(seen);
  let along = d.vec3f(cameras.current.$.up);
  if (length > particle.size * 1e-3) along = seen / length;
  const across = std.cross(along, eye) * (corner.x * particle.size);
  return particle.position + (across + along * (corner.y * (particle.size + length))) * 0.5;
};

/** This type describes a solid that particles collide with, as a signed distance. */
export interface Solid {
  /** Returns the signed distance from `p` to the solid's surface, negative inside. */
  readonly distance: (p: d.v3f) => number;
  /**
   * Returns the direction in which `distance` grows fastest at `p`, of any length. Default an
   * estimate from 4 more calls of `distance`.
   */
  readonly gradient?: (p: d.v3f) => d.v3f;
}

export interface CollideOptions {
  /** Sets the share of a particle's speed into the surface that bounces back out. Default 0.5. */
  readonly bounce?: number;
  /**
   * Sets the share of a particle's speed along the surface that it loses each step it touches.
   * Default 0.
   */
  readonly friction?: number;
}

/** Offsets of a tetrahedron's corners, which estimate a gradient from 4 values. */
const TAPS = [
  [1, -1, -1],
  [-1, -1, 1],
  [-1, 1, -1],
  [1, 1, 1],
] as const;

/** The gradient of `field` times `4 * reach`, from 4 values `reach` away along each axis. */
const slopeOf = (field: (p: d.v3f) => number, reach: number) => (p: d.v3f) => {
  'use gpu';
  let sum = d.vec3f();
  for (const corner of tgpu.unroll(TAPS)) {
    const tap = d.vec3f(corner[0], corner[1], corner[2]);
    sum += tap * field(p + tap * reach);
  }
  return sum;
};

/**
 * Makes a swirling velocity field from a smooth scalar noise, such as `perlin3d.sample`. It flows
 * around itself without gathering or thinning what it carries, as smoke and dust do in air. Add it
 * to a particle's velocity in `update`, scaling the point for the size of the swirls and moving it
 * with time for swirls that change. Each call reads the noise 8 times.
 *
 * @param noise a `'use gpu'` function of a point
 * @returns a `'use gpu'` function from a point to a velocity, about 0.5 long on average for Perlin noise
 */
export function curl(noise: (p: d.v3f) => number) {
  const reach = 0.02;
  const slope = slopeOf(noise, reach);
  return (p: d.v3f) => {
    'use gpu';
    // The cross product of two gradients has no divergence. The second noise is the first, far away
    return std.cross(slope(p), slope(p + d.vec3f(31.4, 47.1, 12.7))) / (16 * reach * reach);
  };
}

/**
 * Makes an `update` that keeps particles out of `solid`. A particle closer to its surface than
 * half its `size` moves out along the gradient, and its speed into the surface bounces back.
 * Pass it as `update`, or call it from your own: `return ground(tumble(pebble, dt))`.
 *
 * @param solid the signed distance of what particles bounce off, and its gradient if known
 * @returns a `'use gpu'` function that takes a particle and returns it collided
 */
export function collide(solid: Solid, options: CollideOptions = {}) {
  const { distance, gradient } = solid;
  const { bounce = 0.5, friction = 0 } = options;

  const slope = slopeOf(distance, 1e-3);
  const gradientAt = (p: d.v3f) => {
    'use gpu';
    if (gradient !== undefined) return gradient(p);
    return slope(p);
  };

  const collided = <P extends Particle>(particle: P): P => {
    'use gpu';
    let next = std.copy(particle);
    const depth = particle.size * 0.5 - distance(particle.position);
    if (depth > 0) {
      const outward = gradientAt(particle.position);
      // A zero gradient, as at a sphere's centre, has no direction to move along
      const steepness = std.dot(outward, outward);
      if (steepness === 0) return next;
      const normal = outward * std.inverseSqrt(steepness);
      next.position = particle.position + normal * depth;
      const into = std.dot(particle.velocity, normal);
      if (into < 0) {
        const along = particle.velocity - normal * into;
        next.velocity = along * (1 - friction) - normal * (into * bounce);
      }
    }
    return next;
  };
  return collided;
}

const BurstData = d.struct({
  position: d.vec3f,
  count: d.u32,
  area: d.vec3f,
  size: d.f32,
  velocity: d.vec3f,
  life: d.f32,
  scatter: d.vec3f,
  variance: d.f32,
  color: d.vec4f,
  /** The emitter's velocity over the last `over` seconds, in which a stream's particles were due. */
  drift: d.vec3f,
  over: d.f32,
  seed: d.f32,
  aged: d.u32,
});

type BurstGpu = d.InferGPU<typeof BurstData> & { own: Particle };

type BurstRecord = d.InferInput<typeof BurstData> & {
  position: [number, number, number];
  area: [number, number, number];
  velocity: [number, number, number];
  scatter: [number, number, number];
  color: [number, number, number, number];
  drift: [number, number, number];
  own?: Record<string, unknown>;
};

const ZERO = [0, 0, 0] as const;
const WHITE = [1, 1, 1, 1] as const;

const copy = (target: number[], source: readonly number[]) => {
  for (let i = 0; i < target.length; i++) target[i] = source[i];
};

const rateOf = (rate: number) => {
  if (!(rate >= 0) || rate === Infinity) {
    throw new RangeError(`particles: a stream takes 0 or more particles a second, got ${rate}.`);
  }
  return rate;
};

/**
 * Draws a system's particles again with another look, such as the ones a list of your own picks.
 *
 * @param system the system that holds the particles
 * @returns a drawing you add to a pass
 */
export function sprites<S extends Schema>(
  system: Pick<Particles<S>, 'pool' | 'particle' | 'drawnParticle' | 'listed'>,
  options: SpriteOptions<S>,
): System['drawing'] {
  const { particle: particleAt, drawnParticle: drawnParticleAt } = system;
  const { draws = system.listed, camera, blend = 'add' } = options;
  const place = options.place ?? facing;
  const shade = options.shade ?? softDisc;

  const at = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    const slot = draws.slot(instanceIndex);
    // A strip of two clockwise triangles split from corner (-1, 1) to (1, -1)
    const corner = d.vec2f(d.f32(vertexIndex >>> 1), d.f32(vertexIndex & 1)) * 2 - 1;
    const world = place(drawnParticleAt(slot), corner);

    return Corner({
      position: cameras.toClip(world),
      world,
      local: corner,
      slot,
    });
  };

  const pixelOf = (corner: d.Infer<typeof Corner>) => {
    'use gpu';
    return shade(particleAt(corner.slot), corner.local, corner);
  };

  const drawing = passes.drawing({
    label: options.label ?? 'particles',
    Vertex: Corner,
    at,
    pixelOf,
    blend: typeof blend === 'string' ? pipelines.blend[blend] : blend,
    primitive: { topology: 'triangle-strip' },
    draw: (pass) => draws.draw(pass),
  });
  return camera ? drawing.pipe(camera.inject()) : drawing;
}

/**
 * Creates a GPU particle system. CPU bursts and kernel `emit` calls allocate ring slots. Fixed
 * steps move particles, and a list of the live ones draws them.
 *
 * @binds 2 storage: `emit`, the pool and its ring counter
 * @binds 1 storage: `alive` or `particle`, the pool
 * @binds 1 storage, 1 uniform: `drawnAt`, the pool and the last `compact`'s `ahead`
 * @binds 3 storage, 1 uniform: spawn reads the queue, ring counter, pool and burst count
 * @binds 1 storage, 1 uniform: the step reads the pool and settings
 * @binds 2 storage, 1 uniform: sprite vertices read the pool, the list and offset before camera fills
 * @binds 1 storage: sprite fragments read the pool
 * @owns 6 or 7 buffers, 2 or 3 pipelines, bind groups, `lists`, a sorter with `order`: the
 * pool, its ring counter, the burst queue and three uniforms; with `order`, the keys and their
 * kernel, and the sorter that orders the live list by them; the list of live particles. Each pass
 * `drawing` is added to builds its pipeline.
 * @records `spawn` once a submission before `compact`, `step` once per fixed step, `compact` once
 * after the steps, then the draw a pass added `drawing` as; `clear` whenever you like.
 * @param options.update a `'use gpu'` function; it and the other shader callbacks carry the fills of what
 * they read beside the camera, such as `tgpu.fn(rise).pipe(noise.inject())`
 * @returns a system you destroy
 */
export function create<S extends Schema = typeof Particle>(
  root: TgpuRoot,
  options: Options<S>,
): Particles<S> {
  const { step, bursts: queueSize = 64, random = Math.random, camera } = options;
  const size = options.capacity;
  if (!Number.isInteger(queueSize) || queueSize < 1)
    throw new RangeError('Particles need a positive integer burst capacity.');
  if (!Number.isInteger(size) || size < 1 || size > 0xffffffff) {
    throw new RangeError('Particles need a positive u32 capacity.');
  }
  checkDispatch(root, 'particles.create', 'capacity', size, rows.WORKGROUP);

  const Row = (options.particle ?? Particle) as unknown as typeof Particle;
  const ownKeys = Object.keys(Row.propTypes).filter((key) => !Object.hasOwn(fields, key));
  const owned = ownKeys.length > 0;
  const { update, born, died, order } = options as unknown as {
    readonly update?: (particle: Particle, dt: number, slot: number) => Particle;
    readonly born?: (particle: Particle, slot: number) => Particle;
    readonly died?: (particle: Particle, slot: number) => void;
    readonly order?: (particle: Particle) => number;
  };
  const Queued = owned
    ? d.struct({ ...BurstData.propTypes, own: Row }).$name('BurstData')
    : BurstData;

  const rowsSchema = d.arrayOf(Row, size);
  const burstsSchema = d.arrayOf(Queued, queueSize);
  checkStorage(root, 'particles.create', 'the particle ring', d.sizeOf(rowsSchema));
  checkStorage(root, 'particles.create', 'the burst queue', d.sizeOf(burstsSchema));
  const poolBuffer = root.createBuffer(rowsSchema).$usage('storage');
  const headBuffer = root.createBuffer(d.atomic(d.u32)).$usage('storage');
  const burstBuffer = root.createBuffer(burstsSchema).$usage('storage');
  const queued = root.createUniform(d.u32);
  // Create the buffers only spawns use now, so a first burst mid-run allocates nothing
  for (const buffer of [headBuffer, burstBuffer, queued.buffer]) root.unwrap(buffer);
  // Track both current and preceding drawing offsets along velocity for motion output
  const ahead = root.createUniform(d.vec2f);
  const aheadNow = () => {
    'use gpu';
    return ahead.$.x;
  };
  const aheadBefore = () => {
    'use gpu';
    return ahead.$.y;
  };
  const drawnAhead = tgpu.accessor(d.f32, history.temporal(aheadNow, aheadBefore));
  const settings = root.createUniform(Settings, { ...defaults, ...options.settings });

  const burstData = burstBuffer.as('readonly');
  const particles = tgpu.accessor(d.arrayOf(Row), byStage(poolBuffer));
  const head = headBuffer.as('mutable');

  const alive = (i: number) => {
    'use gpu';
    return i < size && particles.$[i].age < particles.$[i].life;
  };
  const live: rows.Slots = { capacity: size, alive };

  const particleAt = (i: number) => {
    'use gpu';
    return Row(particles.$[i]);
  };

  const drawnAt = (i: number) => {
    'use gpu';
    const particle = particles.$[i];
    return particle.position + particle.velocity * drawnAhead.$;
  };

  const drawnParticleAt = (i: number) => {
    'use gpu';
    const particle = Row(particles.$[i]);
    particle.position = drawnAt(i);
    return particle;
  };

  const emit = (particle: Particle) => {
    'use gpu';
    const slot = std.atomicAdd(head.$, 1) % size;
    if (born !== undefined) {
      particles.$[slot] = born(Row(particle), slot);
    } else {
      particles.$[slot] = Row(particle);
    }
  };

  const birth = (burst: BurstGpu, index: number) => {
    'use gpu';
    const life = burst.life * (1 + (randf.sample() * 2 - 1) * burst.variance);
    const scale = 1 + (randf.sample() * 2 - 1) * burst.variance;
    const push = randf.inUnitSphere() * burst.scatter;

    let age = d.f32(0);
    if (burst.aged === 1) age = randf.sample() * life;

    const offset = (randf.inUnitCube() * 2 - 1) * burst.area;
    const velocity = burst.velocity + push;
    const seed = randf.sample();
    // A stream's particles left one after another since the last spawn, the first of them longest ago
    const since = burst.over * (1 - (d.f32(index) + randf.sample()) / d.f32(burst.count));

    let particle = Row();
    if (owned) particle = Row(burst.own);
    particle.position = burst.position + offset + (velocity - burst.drift) * since;
    particle.age = age + since;
    particle.velocity = d.vec3f(velocity);
    particle.life = life;
    particle.color = d.vec4f(burst.color);
    particle.size = burst.size * scale;
    particle.seed = seed;
    emit(particle);
  };

  const injected = camera ? root.pipe(camera.inject()) : root;
  let total = 0;
  const spawning = rows.each(
    injected,
    { capacity: size, span: () => total },
    (index) => {
      'use gpu';
      let first = d.u32(0);
      for (let i = d.u32(0); i < queued.$; i++) {
        const burst = (burstData.$ as BurstGpu[])[i];
        if (index < first + burst.count) {
          randf.seed2(d.vec2f(d.f32(index), burst.seed));
          birth(burst, index - first);
          return;
        }
        first += burst.count;
      }
    },
    { label: 'particles_spawn' },
  );

  const stepping = rows.each(
    injected,
    live,
    (i) => {
      'use gpu';
      let next = Row(particles.$[i]);
      if (update !== undefined) next = Row(update(next, d.f32(step), i));
      const velocity =
        (next.velocity + settings.$.gravity * step) * std.exp(-settings.$.drag * step);
      next.position += velocity * step;
      next.age += step;
      next.velocity = d.vec3f(velocity);

      particles.$[i] = Row(next);
      if (died !== undefined && next.age >= next.life) died(next, i);
    },
    { label: 'particles_step' },
  );

  const shown = lists.create(root, live, { draws: [QUAD] });
  const listed = shown.groups[0];

  // Keys the list's entries, then sorts its slots by them in place
  const sorting =
    order &&
    (() => {
      const { capacity, count, dispatch, slot } = listed;
      const keyBuffer = root.createBuffer(d.arrayOf(d.f32, size)).$usage('storage');
      const keys = keyBuffer.as('mutable');
      const keying = rows.each(injected, { capacity, count, dispatch }, (entry) => {
        'use gpu';
        keys.$[entry] = d.f32(order(drawnParticleAt(slot(entry))));
      });
      const sort = sorter.create(root, keyBuffer, { values: shown.slots, count });
      return { keyBuffer, keying, sort };
    })();

  // Reuse burst records until spawn consumes them. Initialize custom fields from a zero particle
  const zero = Row() as unknown as Record<string, unknown>;
  const records: BurstRecord[] = Array.from({ length: queueSize }, () => ({
    position: [0, 0, 0],
    count: 0,
    area: [0, 0, 0],
    scatter: [0, 0, 0],
    velocity: [0, 0, 0],
    size: 0,
    color: [0, 0, 0, 0],
    life: 0,
    variance: 0,
    seed: 0,
    aged: 0,
    drift: [0, 0, 0],
    over: 0,
    ...(owned ? { own: Row() as unknown as Record<string, unknown> } : {}),
  }));
  const pending: BurstRecord[] = [];
  let first = 0;
  interface Flowing {
    readonly burst: Omit<Burst, 'count'>;
    /** Where the burst stood at the last spawn that followed a step. */
    readonly was: [number, number, number];
    owed: number;
    /** Seconds stepped since the last spawn. */
    over: number;
  }
  const streams = new Map<Stream, Flowing>();

  const queue = (
    burst: Omit<Burst, 'count'>,
    count: number,
    was: readonly number[] = burst.position,
    over = 0,
  ) => {
    const record = records[(first + pending.length) % queueSize];
    const kept = Math.min(Math.floor(count), size - total);
    if (pending.length >= queueSize || kept <= 0) return false;

    copy(record.position, burst.position);
    copy(record.area, burst.area ?? ZERO);
    copy(record.velocity, burst.velocity ?? ZERO);
    const { scatter = 0 } = burst;
    if (typeof scatter === 'number') record.scatter.fill(scatter);
    else copy(record.scatter, scatter);
    copy(record.color, burst.color ?? WHITE);
    record.count = kept;
    record.size = burst.size ?? 0.1;
    record.life = burst.life ?? 1;
    record.variance = burst.variance ?? 0.25;
    record.seed = random();
    record.aged = burst.aged ? 1 : 0;
    record.over = over;
    for (let i = 0; i < 3; i++) {
      record.drift[i] = over > 0 ? (burst.position[i] - was[i]) / over : 0;
    }
    if (record.own) {
      const given = (burst.fields ?? {}) as Record<string, unknown>;
      for (const key of ownKeys) record.own[key] = given[key] ?? zero[key];
    }

    pending.push(record);
    total += kept;
    return true;
  };

  const lastDrawn: [number, number] = [0, 0];
  let stepped = 0;

  const guard = uploadGuard(
    'particles: a second `spawn` in one submission would replace the first bursts. Submit between them.',
  );
  let inFlight = 0;
  const destroy = () => {
    for (const buffer of [poolBuffer, headBuffer, burstBuffer, sorting?.keyBuffer]) {
      buffer?.destroy();
    }
    shown.destroy();
    sorting?.sort.destroy();
  };
  const initAsync = (compile = pipelines.compile) =>
    compile([spawning, stepping, shown, ...(sorting ? [sorting.keying, sorting.sort] : [])]);

  const drawing = sprites<typeof Particle>(
    { pool: poolBuffer, particle: particleAt, drawnParticle: drawnParticleAt, listed },
    options as unknown as SpriteOptions,
  );

  const system: Particles<typeof Particle> = {
    capacity: size,
    alive,
    live: () => live,
    particle: particleAt,
    drawnParticle: drawnParticleAt,
    drawnAt,
    emit,
    settings,
    pool: poolBuffer,
    args: shown.args,
    listed,
    drawing: (pass) => {
      const drawn = drawing(pass);
      return {
        ...drawn,
        initAsync: (compile = pipelines.compile) => compile([drawn, { initAsync }]),
      };
    },
    initAsync,

    burst(burst) {
      if (Number.isNaN(burst.count)) throw new RangeError('A burst needs a count, got NaN.');
      return queue(burst, burst.count);
    },

    stream(rate, burst) {
      let current = rateOf(rate);
      const stream: Stream = {
        get rate() {
          return current;
        },
        set rate(next) {
          current = rateOf(next);
        },
        end: () => void streams.delete(stream),
      };
      const [x, y, z] = burst.position;
      streams.set(stream, { burst, was: [x, y, z], owed: 0, over: 0 });
      return stream;
    },

    spawn(pass, frame) {
      for (const [stream, flowing] of streams) {
        const { burst, was, over } = flowing;
        if (stream.rate === 0) copy(was, burst.position);
        const due = Math.floor(flowing.owed);
        if (due > 0 && queue(burst, due, was, over)) flowing.owed -= due;
        if (over > 0) copy(was, burst.position);
        flowing.over = 0;
      }
      if (pending.length === inFlight) return;
      guard(true, pass, frame.encoder);
      if (inFlight)
        throw new Error('particles: settle the previous spawn before uploading more bursts.');
      const count = total;
      inFlight = pending.length;
      frame.onSettle((outcome) => {
        if (outcome === 'submitted') {
          first = (first + inFlight) % queueSize;
          pending.copyWithin(0, inFlight);
          pending.length -= inFlight;
          total -= count;
        }
        inFlight = 0;
      });
      burstBuffer.write(pending as d.InferInput<typeof BurstData>[]);
      queued.write(pending.length);
      spawning.dispatch(pass);
    },

    step(pass) {
      stepping.dispatch(pass);
      stepped += 1;
      // A stream owes at most a pool's worth, however long spawns stop
      for (const [stream, flowing] of streams) {
        flowing.owed = Math.min(flowing.owed + stream.rate * step, size);
        flowing.over += step;
      }
    },

    compact(pass, by) {
      // The preceding offset counts back over the steps since, so motion output sees one path
      const was = lastDrawn[0] - stepped * step;
      stepped = 0;
      if (by !== lastDrawn[0] || was !== lastDrawn[1]) {
        lastDrawn[0] = by;
        lastDrawn[1] = was;
        ahead.write(lastDrawn);
      }
      shown.compact(pass);
      sorting?.keying.dispatch(pass);
      sorting?.sort.sort(pass);
    },

    clear: (target) => poolBuffer.clear(encoderOf(target)),
    destroy,
    [Symbol.dispose]: destroy,
  };
  return system as unknown as Particles<S>;
}
