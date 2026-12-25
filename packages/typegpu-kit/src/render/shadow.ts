import type { CpuRay, CpuView } from '../cameras.ts';
import type { Frame } from '../frames.ts';
import type { Inject } from '../inject.ts';
import type { Drawn } from '../passes.ts';
import {
  checkFilter,
  comparison,
  createShadowMap,
  type MapOptions,
  type Placing,
  type RecordOptions,
  type Redraw,
  type ShadowPasses,
} from './shadowMap.ts';
import { shadowDepth, shadowSampler, shadowShape, shadowView, SunView } from './shared.ts';
import type { TgpuCommandEncoder, TgpuRoot } from 'typegpu';

type Vec3 = readonly [number, number, number];
type Triple = [number, number, number];

/** Configures the sun's shadow, a fixed map or one fitted to a view. */
export interface ShadowMapOptions extends MapOptions {
  /** Sets the width and height of each layer of the map in texels. Default 2048. */
  readonly size?: number;
  /**
   * Sets how far the map reaches towards the sun in world units: from the point it follows, or
   * beyond each cascade with an `eye`. Casters beyond this distance towards the sun cast no
   * shadow. Default twice the extent, or `far` with an `eye`.
   */
  readonly reach?: number;
}

/** Configures a fixed map, a square that `follow` centres. */
export interface FixedShadowOptions extends ShadowMapOptions {
  /**
   * Sets the width of the square covered by the map in world units. The square is centred on the
   * point passed to `follow`. Change it with `setExtent`. A shadow with an `eye` takes none.
   * Default 20.
   */
  readonly extent?: number;
  /** Centres the square here at first. Move it with `follow`. Default the origin. */
  readonly center?: Vec3;
  readonly eye?: never;
  readonly cascades?: never;
  readonly far?: never;
  readonly splits?: never;
  readonly fit?: never;
}

/** Configures a shadow fitted to the view of an `eye`, in cascades. */
export interface FittedShadowOptions extends ShadowMapOptions {
  /**
   * Fits the map to this camera's view, in `cascades` layers that reach `far` from the eye. Each
   * `record` fits them again, so the map follows the camera without `follow`. Default none, a
   * fixed map.
   */
  readonly eye: CpuView;
  /**
   * Splits the view into 1 to 4 cascades, each a layer of the map drawn in a pass of its own.
   * Nearer cascades cover less ground, so their shadows are sharper. Needs an `eye`. Default 1.
   */
  readonly cascades?: 1 | 2 | 3 | 4;
  /**
   * Sets how far from the eye the cascades reach, in world units. Change it with `setFar`. Needs an
   * `eye`. Default 50.
   */
  readonly far?: number;
  /**
   * Places the splits between cascades as fractions of `far`, `cascades - 1` rising values between
   * 0 and 1. Needs an `eye`. Default `(k / cascades)²` after cascade `k`, 0.11 and 0.44 for three.
   */
  readonly splits?: readonly number[];
  /**
   * Places the cascades in the sun's light space whenever the shadow fits them: on each `record`,
   * after `aim` and after `setFar`. Needs an `eye`. Default `lighting.fitSlices`, a sphere around
   * each slice of the view, snapped to whole texels.
   * @cpu
   */
  readonly fit?: CascadeFit;
  readonly extent?: never;
  readonly center?: never;
}

/**
 * What a `fit` places cascades from: the eye, the sun's light space and the shadow's settings.
 * Light space is the world turned so that `right`, `up` and `sun` are its axes.
 */
export interface CascadeFitInput {
  /** Gives the camera the shadow fits, its `eye`. */
  readonly eye: CpuView;
  /** Gives light space's first axis in world space, a unit vector across the sun's rays. */
  readonly right: Vec3;
  /** Gives light space's second axis in world space, a unit vector across the sun's rays. */
  readonly up: Vec3;
  /** Gives light space's third axis in world space, the unit vector towards the sun. */
  readonly sun: Vec3;
  /** Gives how far from the eye the cascades reach, in world units. */
  readonly far: number;
  /**
   * Gives where cascades start and end as fractions of `far`, `cascades + 1` rising values from 0
   * to 1: cascade `k` covers the view from `splits[k]` to `splits[k + 1]`.
   */
  readonly splits: readonly number[];
  /** Gives the width and height of each layer of the map in texels. */
  readonly size: number;
}

/**
 * Places one cascade: a cube in light space around `x`, `y` and `z`, `radius` from its centre to
 * each face. The shadow also reaches `reach` beyond it towards the sun.
 */
export interface CascadePlace {
  /** Sets the cube's centre along `right`, in world units. */
  x: number;
  /** Sets the cube's centre along `up`, in world units. */
  y: number;
  /** Sets the cube's centre along `sun`, in world units. */
  z: number;
  /** Sets the distance from the cube's centre to each face, above 0, in world units. */
  radius: number;
}

/**
 * Places each cascade, writing `places[k]` for cascade `k`, and returns whether it placed them.
 * When it returns false, as when the eye has no view yet, every point is sunlit until it places
 * them. `lighting.fitSlices` is the default.
 */
export type CascadeFit = (input: CascadeFitInput, places: CascadePlace[]) => boolean;

/**
 * Configures the sun's shadow. A fixed map covers a square that `follow` centres and takes
 * `extent`. A shadow with an `eye` fits its cascades to that view and takes `cascades`, `far` and
 * `splits`.
 */
export type ShadowOptions = FixedShadowOptions | FittedShadowOptions;

/** Chooses the cascades that draw this frame, by index from the nearest, for `prepare` or `record`. */
export type ShadowPrepareOptions = Redraw<number>;

/** Configures one frame's `record` of the sun's shadow. */
export type ShadowRecordOptions = RecordOptions<number>;

/**
 * The sun's shadow: depth from the sun, a layer per cascade. Use `light.shadow.add(renderer)` to
 * build caster pipelines with depth bias, and `record` to draw them each frame. The `enabled`
 * option controls whether it records.
 */
export interface SunShadow extends ShadowPasses {
  /** Gives the reach towards the sun in world units. */
  readonly reach: number;
  /**
   * Aims the map along `direction` towards the sun. The vector can have any length; zero leaves
   * the direction unchanged. The lighting aims it along `sunDirection` at creation, and `record`
   * aims it again when `light.settings` has received a new one. Call this yourself to cast a
   * shadow from another direction.
   */
  aim(direction: Vec3): void;
  /**
   * Chooses the cascades that draw this frame before `renderer.cull`, which then culls only their
   * layers. The next `record` draws exactly these and ignores its own `redraw`. Call it after
   * moving the shadow, in the frame that records: a change before that `record`, such as `aim` or
   * `setSize`, drops the choice. Without it, culling covers every cascade.
   */
  prepare(options?: ShadowPrepareOptions): void;
  /**
   * Clears the map in a depth pass per cascade that `redraw` picks and draws the casters built by
   * `add`. Call this while recording each frame, before drawing shaded surfaces. When disabled, it
   * draws nothing and makes every point sunlit. A frame that draws no cascade writes a timer's
   * timestamps from an empty compute pass.
   */
  record(
    frame: Frame | TgpuCommandEncoder,
    casters: Drawn | readonly Drawn[],
    options?: ShadowRecordOptions,
  ): void;
}

/** This sun shadow covers a square that `follow` centres. */
export interface Shadow extends SunShadow {
  /** Gives the width of the covered square in world units. */
  readonly extent: number;
  /**
   * Centres the square on `point`. It snaps to whole texels to keep shadow edges stable as the
   * point moves. The initial centre is the origin.
   */
  follow(point: Vec3): void;
  /**
   * Sets the square width to `extent` world units without replacing pipelines. `reach` defaults
   * to twice the extent. Increasing the width covers more of the scene with the same texel
   * count.
   */
  setExtent(extent: number, reach?: number): void;
}

/** This sun shadow fits its cascades to the view of the `eye` it was given in each `record`. */
export interface Cascades extends SunShadow {
  /** Gives the number of cascades, each a layer of the map. */
  readonly cascades: number;
  /** Gives how far from the eye the cascades reach, in world units. */
  readonly far: number;
  /**
   * Sets how far from the eye the cascades reach without replacing pipelines. `reach` defaults to
   * `far`. The next `record` fits the cascades to it.
   */
  setFar(far: number, reach?: number): void;
}

const Y: Vec3 = [0, 1, 0];
const Z: Vec3 = [0, 0, 1];
const CORNERS = [
  [-1, -1],
  [1, -1],
  [-1, 1],
  [1, 1],
] as const;
/** The screen corners, then the middle, whose rays bound the view. */
const RAYS = [...CORNERS, [0, 0]] as const;
/** Where a disabled shadow puts every point, beyond the far end of each cascade. */
const BEYOND = 2;
/** Floats before the first cascade, and in each, of `SunView`. */
const LIGHT = 16;
const CASCADE = 8;

const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

const cross = (a: Vec3, b: Vec3, out: Triple) => {
  out[0] = a[1] * b[2] - a[2] * b[1];
  out[1] = a[2] * b[0] - a[0] * b[2];
  out[2] = a[0] * b[1] - a[1] * b[0];
};

const positive = (what: string, value: number) => {
  if (!(value > 0 && Number.isFinite(value))) {
    throw new RangeError(`A shadow's ${what} is above 0, got ${value}.`);
  }
};

/**
 * Rounds a radius up to 1/256 of its power of two, so the float noise of a turning camera never
 * moves the texel grid.
 */
const steady = (radius: number) => {
  const step = 2 ** (Math.floor(Math.log2(radius)) - 8);
  return Math.ceil(radius / step) * step;
};

const splitsOf = (cascades: number, given: readonly number[] | undefined) => {
  if (given === undefined) {
    return Array.from({ length: cascades + 1 }, (_, k) => (k / cascades) ** 2);
  }
  const rising = given.every((at, i) => at > (given[i - 1] ?? 0) && at < 1);
  if (given.length !== cascades - 1 || !rising) {
    throw new RangeError(
      `A shadow with ${cascades} cascades needs ${cascades - 1} strictly increasing \`splits\` between 0 and 1, excluding both endpoints. Got [${given.join(', ')}].`,
    );
  }
  return [0, ...given, 1];
};

const snap = (value: number, texel: number) => Math.round(value / texel) * texel;

// Scratch for `fitSlices`, filled anew by each call
const rays = RAYS.map((): CpuRay<Triple> => ({ origin: [0, 0, 0], direction: [0, 0, 0] }));
const axis = rays[CORNERS.length];
const middlePoint: Triple = [0, 0, 0];

/** Measures how far the view's corners lie from its axis at `depth` from the eye, squared. */
const across = (depth: number) => {
  let widest = 0;
  for (let c = 0; c < CORNERS.length; c++) {
    const { origin, direction } = rays[c];
    const along = depth / dot(direction, axis.direction);
    let squared = 0;
    for (let i = 0; i < 3; i++) {
      const offset =
        origin[i] + direction[i] * along - (axis.origin[i] + axis.direction[i] * depth);
      squared += offset * offset;
    }
    widest = Math.max(widest, squared);
  }
  return widest;
};

/**
 * Fits a sphere around each cascade's slice of the eye's view and snaps its centre to whole
 * texels across the sun's rays. The sphere keeps its size as the eye turns, so shadow edges hold
 * still. This is a fitted shadow's default `fit`; a fit of your own can call it and move what it
 * placed.
 *
 * @param input the eye, the sun's light space and the shadow's settings
 * @param places the places it writes, one per cascade
 * @returns whether it placed them, false while the eye has no view
 */
export function fitSlices(input: CascadeFitInput, places: CascadePlace[]): boolean {
  const { eye, right, up, sun, far, splits, size } = input;
  // A camera never written has no view to fit
  let finite = true;
  for (let c = 0; c < rays.length; c++) {
    const { origin, direction } = rays[c];
    eye.ray(RAYS[c][0], RAYS[c][1], rays[c]);
    for (let i = 0; i < 3; i++) finite &&= Number.isFinite(origin[i] + direction[i]);
  }
  const [x, y, z] = axis.direction;
  if (!finite || !(x * x + y * y + z * z > 0)) return false;

  for (let k = 0; k < places.length; k++) {
    const near = far * splits[k];
    const farther = far * splits[k + 1];
    const nearWidth = across(near);
    const farWidth = across(farther);
    const middle = Math.min(
      Math.max((near + farther) / 2 + (farWidth - nearWidth) / (2 * (farther - near)), near),
      farther,
    );
    const radius = steady(
      Math.sqrt(Math.max((middle - near) ** 2 + nearWidth, (farther - middle) ** 2 + farWidth)),
    );
    for (let i = 0; i < 3; i++) middlePoint[i] = axis.origin[i] + axis.direction[i] * middle;
    const texel = (radius * 2) / size;
    const place = places[k];
    place.x = snap(dot(right, middlePoint), texel);
    place.y = snap(dot(up, middlePoint), texel);
    place.z = dot(sun, middlePoint);
    place.radius = radius;
  }
  return true;
}

/**
 * Creates the sun's shadow pass and the injection that fills its shading resources. `sunward`
 * views the sun direction in the settings' CPU copy, which `record` follows when it changes.
 */
export function createShadow(
  root: TgpuRoot,
  options: ShadowOptions,
  sunward: Float32Array,
  sampler: ReturnType<typeof comparison>,
) {
  const { size = 2048, filter = 4, lift = 1, eye, fit = fitSlices, cascades = 1 } = options;
  checkFilter(filter, lift);
  if (!eye && (options.cascades ?? options.far ?? options.splits ?? options.fit) !== undefined) {
    throw new Error(
      'Set `eye` when using `cascades`, `far`, `splits` or `fit`. These options fit the shadow to a view.',
    );
  }
  if (eye && (options.extent ?? options.center) !== undefined) {
    throw new Error(
      'A shadow with an `eye` fits itself to the view, so it takes no `extent` or `center`.',
    );
  }
  if (![1, 2, 3, 4].includes(cascades)) {
    throw new RangeError(`A shadow has 1 to 4 cascades, got ${cascades}.`);
  }

  let extent = options.extent ?? 20;
  let far = options.far ?? 50;
  let reach = options.reach ?? (eye ? far : extent * 2);
  positive('extent', extent);
  positive('far', far);
  positive('reach', reach);

  const center: Triple = [...(options.center ?? [0, 0, 0])];
  const sun: Triple = [0, 1, 0];
  const right: Triple = [1, 0, 0];
  const up: Triple = [0, 0, -1];
  const places = Array.from({ length: cascades }, (): CascadePlace => ({
    x: 0,
    y: 0,
    z: 0,
    radius: 1,
  }));
  const fitting = {
    eye: eye!,
    right,
    up,
    sun,
    far,
    splits: splitsOf(cascades, options.splits),
    size,
  };

  const aim = (direction: ArrayLike<number>) => {
    const length = Math.hypot(direction[0], direction[1], direction[2]);
    if (!(length > 0)) return;
    for (let i = 0; i < 3; i++) sun[i] = direction[i] / length;
    // Choose an axis away from the sun direction so the cross product is nonzero
    cross(Math.abs(sun[1]) > 0.99 ? Z : Y, sun, right);
    const width = Math.hypot(right[0], right[1], right[2]);
    for (let i = 0; i < 3; i++) right[i] /= width;
    cross(sun, right, up);
  };
  /** The sun direction last read from the settings, whose CPU copy stays zero until written. */
  const seen: Triple = [0, 0, 0];

  // The matrices are column-major and updated in place
  const view = new Float32Array(16);
  const projection = new Float32Array(16);
  view[15] = 1;
  projection[15] = 1;

  const place = ({ floats, views, used, size: texels }: Placing, on: boolean) => {
    if (seen.some((s, i) => s !== sunward[i])) {
      for (let i = 0; i < 3; i++) seen[i] = sunward[i];
      aim(seen);
    }
    // View rows hold the light's axes
    for (let i = 0; i < 3; i++) {
      floats[i * 4] = view[i * 4] = right[i];
      floats[i * 4 + 1] = view[i * 4 + 1] = up[i];
      floats[i * 4 + 2] = view[i * 4 + 2] = sun[i];
    }
    floats[15] = 1;

    fitting.far = far;
    fitting.size = texels;
    if (!eye) {
      const radius = extent / 2;
      const texel = extent / texels;
      const [x, y] = [snap(dot(right, center), texel), snap(dot(up, center), texel)];
      places[0] = { x, y, z: dot(sun, center) - radius, radius };
    }
    const fits = on && (!eye || fit(fitting, places));
    for (let k = 0; k < cascades; k++) {
      const { x, y, z, radius } = places[k];
      const at = LIGHT + k * CASCADE;
      if (!fits) {
        floats[at + 2] = 0;
        floats[at + 6] = BEYOND;
        continue;
      }
      // The eye sits at the top of the cascade's depth, which a fixed square extends both ways
      const top = z + radius + reach;
      const span = eye ? radius * 2 + reach : reach * 2;
      used[k] = 1;
      view[12] = -x;
      view[13] = -y;
      view[14] = -top;
      projection[0] = projection[5] = 1 / radius;
      projection[10] = -1 / span;
      views.write(k, view, projection);
      floats[at] = floats[at + 1] = 1 / radius;
      floats[at + 2] = -1 / span;
      floats[at + 3] = (radius * 2) / texels;
      floats[at + 4] = -x / radius;
      floats[at + 5] = -y / radius;
      floats[at + 6] = top / span;
    }
  };

  const map = createShadowMap(root, {
    ...options,
    size,
    label: 'shadow',
    groups: cascades,
    each: 1,
    uniform: root.createUniform(SunView),
    head: LIGHT,
    stride: CASCADE,
    nameOf: (cascade) => cascade,
    place,
  });
  const shape = { side: Math.sqrt(filter), lift, cascades };
  const inject: Inject = (cfg) =>
    cfg
      .with(shadowShape, shape)
      .with(shadowView, map.uniform)
      .with(shadowDepth, () => map.depth.$)
      .with(shadowSampler, () => sampler.$);

  const common = {
    get reach() {
      return reach;
    },
    aim,
    inject: () => inject,
  };
  const fixed = {
    get extent() {
      return extent;
    },
    follow(target: Vec3) {
      for (let i = 0; i < 3; i++) center[i] = target[i];
    },
    setExtent(next: number, nextReach = next * 2) {
      positive('extent', next);
      positive('reach', nextReach);
      extent = next;
      reach = nextReach;
    },
  };
  const fitted = {
    cascades,
    get far() {
      return far;
    },
    setFar(next: number, nextReach = next) {
      positive('far', next);
      positive('reach', nextReach);
      far = next;
      reach = nextReach;
    },
  };

  return Object.defineProperties(map.handle, {
    ...Object.getOwnPropertyDescriptors(common),
    ...Object.getOwnPropertyDescriptors(eye ? fitted : fixed),
  }) as unknown as Shadow | Cascades;
}
