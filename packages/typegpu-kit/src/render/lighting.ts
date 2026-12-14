import { type Checked, type Inject } from '../inject.ts';
import { type Candidates } from '../grid.ts';
import { define, type Table, type RowId } from '../table.ts';
import { d, std, tgpu, type TgpuCommandEncoder, type TgpuRoot, type TgpuUniform } from 'typegpu';
import {
  beams,
  pcf,
  LightSettings,
  lightSettings,
  Light,
  pointLightFields,
  pointLights,
  pointsArriving,
  pointShadowing,
  shadowSampler,
  shadowShape,
  Spot,
  spotLightFields,
} from './shared.ts';
import {
  createShadow,
  type Cascades,
  type Shadow,
  type ShadowOptions,
  type SunShadow,
  checkFilter,
  comparison,
  depthLayers,
  type Resizable,
  type ShadowPasses,
} from './shadow.ts';
import * as pipelines from '../pipelines.ts';
import type * as passes from '../passes.ts';
import type { Drawn } from '../passes.ts';
import { onSettle, type Frame, type Outcome } from '../frames.ts';
import { untimedFrame, type TimestampWrites } from '../profiler.ts';
import { mat4, vec3 } from 'wgpu-matrix';
import {
  ambient,
  attenuation,
  beam,
  falloff,
  fog as fogHook,
  Material,
  reflect,
  sunShadow as sunShadowHook,
  type AmbientHook,
  type AttenuationHook,
  type FogHook,
  type ReflectHook,
  type Point,
  type SunShadowHook,
} from './shading.ts';

export { Light, Spot } from './shared.ts';
export { fitSlices } from './shadow.ts';
export type {
  CascadeFit,
  CascadeFitInput,
  CascadePlace,
  Cascades,
  FittedShadowOptions,
  FixedShadowOptions,
  Shadow,
  ShadowMapOptions,
  ShadowOptions,
  ShadowPrepareOptions,
  ShadowRecordOptions,
  SunShadow,
} from './shadow.ts';

/** Defines the schema for the sun, sky and fog settings in `light.settings`. */
export const Settings = LightSettings;

/**
 * The default settings provide a white sun, a pale blue sky, dark brown ground and no fog.
 * `sunDirection` is `[0.4, 1, 0.3]`, `sunColor` is white and `sunIntensity` is 1. A white matte
 * surface facing the sun has a brightness of about 1.
 *
 * `skyTop` is `[0.2, 0.26, 0.36]`, `skyBottom` is `[0.06, 0.05, 0.045]`, and both `skyIntensity`
 * and `skyReflection` are 1. `fogColor` is the pale grey-blue `[0.55, 0.62, 0.7]`. `fogDensity`,
 * `fogFalloff` and `fogStart` are 0.
 */
export const defaults: d.Infer<typeof Settings> = {
  sunDirection: d.vec3f(0.4, 1, 0.3),
  sunIntensity: 1,
  sunColor: d.vec3f(1, 1, 1),
  skyIntensity: 1,
  skyTop: d.vec3f(0.2, 0.26, 0.36),
  fogDensity: 0,
  skyBottom: d.vec3f(0.06, 0.05, 0.045),
  fogFalloff: 0,
  fogColor: d.vec3f(0.55, 0.62, 0.7),
  skyReflection: 1,
  fogStart: 0,
};

/**
 * These functions control how `shading.shade` lights a surface. Pipelines use them through
 * `lighting.inject()`. The functions are fixed when you create the lighting.
 */
export interface Shading {
  /** Computes how a surface reflects the sun and each point light. Default `shading.pbr`. */
  readonly reflect?: ReflectHook;
  /** Computes ambient light. Default `shading.hemisphere`. */
  readonly ambient?: AmbientHook;
  /**
   * Gives the light the air adds between the eye and a point, and the share of the point's light
   * it lets through. Default `shading.heightFog`.
   */
  readonly fog?: FogHook;
  /**
   * Returns the share of sunlight that reaches a point. A value of 0 means full shadow and 1
   * means full light. Values above 1 can model focused light, such as light through moving
   * water. Default `shading.sunShadowed`, which reads the shadow map.
   */
  readonly sunShadow?: SunShadowHook;
  /**
   * Returns the share of a point or spot light's intensity that reaches a point. Default
   * `shading.reaching`, which multiplies `falloff`, `beamOf` and `shading.lampShadowed`.
   */
  readonly attenuation?: AttenuationHook;
}

/** Any of the four tables of lights a lighting reads. */
export type LightTable = PointLights | MovingPointLights | SpotLights | MovingSpotLights;

/**
 * Point lights from a table you own. Its definition decides whether lights have cones and whether
 * kernels write their positions. Every lit point visits each slot up to the table's highest live
 * one, unless `candidates` names the slots that may reach it.
 */
export interface TablePoints {
  /**
   * Supplies a table of `lighting.PointLight`, `MovingPointLight`, `SpotLight` or
   * `MovingSpotLight`. Its fields start at zero, so give it `defaults` such as `lighting.WHITE`.
   * Flush and destroy it yourself. Default none, lights from `light` or `spot`.
   */
  readonly table: LightTable;
  /**
   * Limits the loop to lights that may reach each shaded point, as `grid.Candidates` name them.
   * Default every live slot.
   */
  readonly candidates?: Candidates;
  readonly light?: never;
  readonly spot?: never;
  readonly count?: never;
}

/** What point lights from a `'use gpu'` function share. Attach the function's fills with `pipe`. */
interface FunctionPoints {
  /**
   * Sets how many slots, from 0, every lit point visits. Required unless `candidates` names them.
   * A light with range 0 lights nothing. Default none, the slots `candidates` names.
   */
  readonly count?: number;
  /**
   * Limits the loop to lights that may reach each shaded point, such as the slots a neighbour
   * grid finds. Each light still contributes only within its range. Default `count` slots.
   */
  readonly candidates?: Candidates;
  readonly table?: never;
}

/** Point lights that a `'use gpu'` function returns by slot, lighting every direction. */
export interface LightPoints extends FunctionPoints {
  /** Returns the light at a slot. Default none, lights from `table` or `spot`. @gpu */
  readonly light: (slot: number) => Light;
  readonly spot?: never;
}

/** Spot lights that a `'use gpu'` function returns by slot, each with an aim and a cone. */
export interface SpotPoints extends FunctionPoints {
  /**
   * Returns the spot light at a slot, whose `cone` comes from `lighting.cone`. Default none,
   * lights from `table` or `light`.
   * @gpu
   */
  readonly spot: (slot: number) => Spot;
  readonly light?: never;
}

/** Point lights: a table you own, or a `'use gpu'` function of the slot. */
export type PointsOptions = TablePoints | LightPoints | SpotPoints;

export interface Options {
  /**
   * Sets initial sun, sky and fog values over `defaults`. Default `defaults`, which has no fog.
   */
  readonly settings?: Partial<d.InferInput<typeof Settings>>;
  /**
   * Sets the functions that `shading.shade` calls. Default `pbr`, `hemisphere`, `heightFog`,
   * `sunShadowed` and `reaching`.
   */
  readonly shading?: Shading;
  /** Enables point lights from a table or a function. Default none. */
  readonly points?: PointsOptions;
  /** Enables and configures the shadow from the sun. Default none. */
  readonly shadow?: ShadowOptions | SunShadowDefinition;
  /**
   * Gives up to `count` point or spot lights a shadow each, as inline options or from
   * `lighting.pointShadow`, which `light.pointShadow.cast` assigns. Needs `points.table` of lights
   * the CPU places, not a moving one. Default none.
   */
  readonly pointShadow?: PointShadowOptions | PointShadowDefinition;
}

/** This schema holds the first candidate index and the number of indices in a range. */
export const Span = /* @__PURE__ */ d.struct({ first: d.u32, count: d.u32 });

export const PointLight = /* @__PURE__ */ define('PointLight', { host: pointLightFields });

const { position: positionField, ...unmoved } = pointLightFields;

/**
 * This point-light table stores positions in a device field. Kernels write positions through
 * `MovingPointLight.device.$[slot].position`.
 */
export const MovingPointLight = /* @__PURE__ */ define('MovingPointLight', {
  host: unmoved,
  device: { position: positionField },
});

export const SpotLight = /* @__PURE__ */ define('SpotLight', { host: spotLightFields });

const { position: _moved, ...unmovedSpot } = spotLightFields;

/**
 * This spot-light table stores positions in a device field. Kernels write positions through
 * `MovingSpotLight.device.$[slot].position`.
 */
export const MovingSpotLight = /* @__PURE__ */ define('MovingSpotLight', {
  host: unmovedSpot,
  device: { position: positionField },
});

/** A table of point lights whose positions the CPU writes. */
export type PointLights = Table<typeof PointLight>;
/** A table of point lights whose positions kernels write. */
export type MovingPointLights = Table<typeof MovingPointLight>;
/** A table of spot lights whose positions the CPU writes. */
export type SpotLights = Table<typeof SpotLight>;
/** A table of spot lights whose positions kernels write. */
export type MovingSpotLights = Table<typeof MovingSpotLight>;

/**
 * Holds white, intensity 1 and range 10, for the `defaults` of a table of point lights, since
 * table fields start at zero: `table.create(root, lighting.PointLight, { capacity, defaults: {
 * ...lighting.WHITE } })`.
 */
export const WHITE: {
  readonly intensity: number;
  readonly color: d.v3f;
  readonly range: number;
} = Object.freeze({
  intensity: 1,
  color: d.vec3f(1),
  range: 10,
});

/** Holds `WHITE` with an aim straight down and a full cone, for a table of spot lights. */
export const WHITE_SPOT: typeof WHITE & {
  readonly aim: d.v3f;
  readonly cone: d.v2f;
} = Object.freeze({
  ...WHITE,
  aim: d.vec3f(0, -1, 0),
  cone: d.vec2f(0, 1),
});

/**
 * Returns a cone's scale and offset for a spot light's `cone`, from its inner and outer
 * half-angles in radians. Light falls from full at `inner` to none at `outer`, as glTF's spot
 * lights do. It runs on the CPU and in shaders.
 */
export const cone = (inner: number, outer: number) => {
  'use gpu';
  const edge = std.cos(outer);
  const scale = 1 / std.max(std.cos(inner) - edge, 1e-3);
  return d.vec2f(scale, -edge * scale);
};

export interface Lighting extends Disposable {
  /**
   * Holds the sun, sky and fog values from `defaults` and the `settings` option. Use `patch` to
   * upload only the fields you supply. The shadow's next `record` follows a `sunDirection` written
   * here.
   */
  readonly settings: TgpuUniform<typeof Settings>;
  /** Provides the sun shadow when enabled in the options. */
  readonly shadow?: Shadow | Cascades;
  /** Provides the point and spot lights' shadows when enabled in the options. */
  readonly pointShadow?: PointShadow;
  /**
   * Fills the shading hooks and resources for pipelines created from the configuration you pipe
   * it into.
   */
  inject(): Inject;
  /** Compiles the pipelines of its shadows. Resolves at once without one. */
  initAsync(compile?: pipelines.Compile): Promise<void>;
  /** Destroys the shadows' maps and the casters added to them. */
  destroy(): void;
}

type Sized<O> = O extends { resizable: true } ? Resizable : {};
type SunOf<O> = (O extends { eye: object } ? Cascades : Shadow) & Sized<O>;

export interface SunShadowDefinition<S extends SunShadow = SunShadow> {
  readonly options: ShadowOptions;
  create(root: TgpuRoot): S;
}

/**
 * Describes a sun shadow for `lighting.create` or a standalone map you aim yourself.
 *
 * @returns a definition for creating the sun shadow map
 */
export function sunShadow<const O extends ShadowOptions = {}>(
  options: O = {} as O,
): SunShadowDefinition<SunOf<O>> {
  return {
    options,
    create(root) {
      const shadow = createShadow(root, options, new Float32Array(3));
      shadow.aim([defaults.sunDirection.x, defaults.sunDirection.y, defaults.sunDirection.z]);
      return shadow as SunOf<O>;
    },
  };
}

/** This lighting includes `shadow` and `pointShadow` when the options enable them. */
export type LightingOf<O> = Lighting &
  (O extends { shadow: infer S }
    ? { readonly shadow: S extends SunShadowDefinition<infer M> ? M : SunOf<S> }
    : {}) &
  (O extends { pointShadow: infer P }
    ? {
        readonly pointShadow: P extends PointShadowDefinition<infer M> ? M : PointShadow & Sized<P>;
      }
    : {});

/** A lighting whose sun casts a shadow, from one map or from cascades. */
export type Shadowed = Lighting & { readonly shadow: SunShadow };

/** A lighting whose point or spot lights cast shadows. */
export type PointShadowed = Lighting & { readonly pointShadow: PointShadow };

type PointTable = Pick<
  typeof PointLight,
  'span' | 'alive' | 'position' | 'intensity' | 'color' | 'range'
>;
type SpotTable = PointTable & Pick<typeof SpotLight, 'aim' | 'cone'>;

interface Source {
  readonly reach: (slot: number) => d.v4f;
  /** Tests a slot whose range reaches the point. Without it, every such slot is live. */
  readonly live?: (slot: number) => boolean;
  readonly glow: (slot: number) => d.v4f;
}

/** Candidates whose index is the slot when they have no `slot`. */
type Slots = Omit<Candidates, 'slot'> & Partial<Pick<Candidates, 'slot'>>;

// Empty slots retain light data, so a passing range test must also check the live bit
const tableSource = (rows: PointTable): Source => {
  const lightReach = (slot: number) => {
    'use gpu';
    return d.vec4f(rows.position(slot), rows.range(slot));
  };
  const lightGlow = (slot: number) => {
    'use gpu';
    return d.vec4f(rows.color(slot), rows.intensity(slot));
  };
  return { reach: lightReach, live: rows.alive, glow: lightGlow };
};

const tableCone = (rows: SpotTable) => {
  const spotCone = (toLight: d.v3f, slot: number) => {
    'use gpu';
    return beam(toLight, rows.aim(slot), rows.cone(slot));
  };
  return spotCone;
};

// The compiler merges these calls when both results are needed
const functionSource = (lightAt: (slot: number) => Light | Spot): Source => {
  const lightReach = (slot: number) => {
    'use gpu';
    const light = lightAt(slot);
    return d.vec4f(light.position, light.range);
  };
  const lightGlow = (slot: number) => {
    'use gpu';
    const light = lightAt(slot);
    return d.vec4f(light.color, light.intensity);
  };
  return { reach: lightReach, glow: lightGlow };
};

const functionCone = (spotAt: (slot: number) => Spot) => {
  const spotCone = (toLight: d.v3f, slot: number) => {
    'use gpu';
    const spot = spotAt(slot);
    return beam(toLight, spot.aim, spot.cone);
  };
  return spotCone;
};

/**
 * The range test must surround `reflect` so out-of-range lights skip reflection even if the
 * compiler flattens the loop. Colour and intensity load only for a light whose share is above 0.
 */
const candidateLights = (candidates: Slots, source: Source, reflects: boolean) => {
  const { ranges, range: rangeOf, slot: slotOf } = candidates;
  const { reach: reachOf, live, glow: glowOf } = source;

  const pointLightSum = (material: Material, point: Point) => {
    'use gpu';
    let color = d.vec3f();
    for (let r = d.u32(0); r < ranges; r++) {
      const span = rangeOf(point.position, r);
      const end = span.first + span.count;
      for (let i = d.u32(span.first); i < end; i++) {
        const slot = slotOf === undefined ? i : slotOf(i);
        const reach = reachOf(slot);
        const toLight = reach.xyz - point.position;
        const squared = std.dot(toLight, toLight);
        // At zero distance, the direction to the light is undefined
        if (squared < reach.w * reach.w && squared > 0 && (live === undefined || live(slot))) {
          const distance = std.sqrt(squared);
          const direction = toLight / distance;
          const share = attenuation.$(point, direction, distance, reach.w, slot);
          if (share > 0) {
            const glow = glowOf(slot);
            const radiance = glow.xyz * (glow.w * share);
            if (reflects) color += reflect.$(material, point, direction, radiance);
            else color += radiance;
          }
        }
      }
    }
    return color;
  };
  return pointLightSum;
};

/** The point-light loops: reflected by a material, and arriving from every direction. */
const loopsOf = (candidates: Slots, source: Source) => {
  const arriving = candidateLights(candidates, source, false);
  return {
    reflected: candidateLights(candidates, source, true),
    arriving: (point: Point) => {
      'use gpu';
      return arriving(Material(), point);
    },
  };
};

const everySlot = (span: () => number): Slots => {
  const allSlots = (_position: d.v3f, _r: number) => {
    'use gpu';
    return Span({ first: 0, count: span() });
  };
  return { ranges: 1, range: allSlots };
};

function validatePoints(points: PointsOptions) {
  const given = points.table;
  const lightAt = points.light;
  const spotAt = points.spot;
  const candidates = points.candidates;
  const count = points.count;

  const sources = [given, lightAt, spotAt].filter((source) => source !== undefined).length;
  if (sources !== 1) {
    throw new Error(
      'lighting.create reads point lights from one of `points.table`, `points.light` and `points.spot`.',
    );
  }
  if (given && count !== undefined) {
    throw new Error(
      "lighting.create visits a table's slots up to its highest live one, so `points.count` goes with a light function.",
    );
  }
  if (!given && count === undefined && !candidates) {
    throw new Error(
      'lighting.create requires `points.count` or `points.candidates` with a light function.',
    );
  }
  if (count !== undefined && !(Number.isInteger(count) && count >= 0)) {
    throw new RangeError(
      `lighting.create requires \`points.count\` to be a whole number. Received ${count}.`,
    );
  }
  if (candidates && !(Number.isInteger(candidates.ranges) && candidates.ranges >= 1)) {
    throw new RangeError(
      `lighting.create requires \`points.candidates.ranges\` to be an integer of at least 1. Received ${candidates.ranges}.`,
    );
  }
}

/** Light arriving before visibility, the surface cosine and the material response. */
export const Incident = /* @__PURE__ */ d.struct({
  slot: d.u32,
  direction: d.vec3f,
  distance: d.f32,
  range: d.f32,
  radiance: d.vec3f,
});

export interface LocalLights {
  integrate<S extends d.AnyWgslData>(
    context: S,
    evaluate: (ctx: d.InferGPU<S>, light: d.InferGPU<typeof Incident>) => d.v3f,
  ): (position: d.v3f, ctx: d.InferGPU<S>) => d.v3f;
}

/**
 * Sums your response to each local light that reaches a position.
 * @binds 2 storage, 1 uniform: a table's host rows, live bits and span, plus a storage
 * buffer for device positions when present. A function and candidates bind their own inputs.
 *
 * @param points the light table or shader readers and optional candidate selection
 * @returns an integrator that builds a shader function for your light response
 */
export function local(points: PointsOptions): LocalLights {
  validatePoints(points);
  const rows = points.table?.gpu;
  const source = rows ? tableSource(rows) : functionSource((points.light ?? points.spot)!);
  const coneOf = rows
    ? 'aim' in rows
      ? tableCone(rows)
      : undefined
    : points.spot
      ? functionCone(points.spot)
      : undefined;
  const count = points.count ?? 0;
  const span = () => {
    'use gpu';
    return d.u32(count);
  };
  const {
    ranges,
    range: rangeOf,
    slot: slotOf,
  } = points.candidates ?? everySlot(rows?.span ?? span);
  const { reach, live, glow } = source;
  return {
    integrate(Context, evaluate) {
      return tgpu.fn(
        [d.vec3f, Context],
        d.vec3f,
      )((position, ctx) => {
        'use gpu';
        let sum = d.vec3f();
        for (let r = d.u32(0); r < ranges; r++) {
          const slots = rangeOf(position, r);
          const end = slots.first + slots.count;
          for (let i = d.u32(slots.first); i < end; i++) {
            const slot = slotOf === undefined ? i : slotOf(i);
            if (live !== undefined && !live(slot)) continue;
            const lamp = reach(slot);
            const delta = lamp.xyz - position;
            const squared = std.dot(delta, delta);
            if (lamp.w <= 0 || squared <= 0 || squared >= lamp.w * lamp.w) continue;
            const distance = std.sqrt(squared);
            const direction = delta / distance;
            const share =
              falloff(distance, lamp.w) * (coneOf === undefined ? 1 : coneOf(direction, slot));
            if (share > 0) {
              const color = glow(slot);
              sum += evaluate(
                ctx,
                Incident({
                  slot,
                  direction,
                  distance,
                  range: lamp.w,
                  radiance: color.xyz * (color.w * share),
                }),
              );
            }
          }
        }
        return sum;
      });
    },
  };
}

const tables = /* @__PURE__ */ [PointLight, MovingPointLight, SpotLight, MovingSpotLight].map(
  (rows) => {
    const source = tableSource(rows);
    const spread = 'aim' in rows ? tableCone(rows) : undefined;
    return { source, cone: spread, loops: loopsOf(everySlot(rows.span), source) };
  },
);

/**
 * Creates lighting with a sun, sky and fog. It can also read point lights from a table or a
 * function and cast shadows. Pipe its injection into each pipeline that uses it. Throws if
 * `points` names no source or more than one, a light function has neither `count` nor
 * `candidates`, a table comes with `count`, or `candidates.ranges` is anything other than a
 * positive integer.
 *
 * @injects hook the shading hooks its options name: `reflect`, `ambient`, `fog`, `sunShadow` and
 * `attenuation`
 * @injects definition the sun, sky and fog, the shadows and the point lights, which `shading`
 * reads
 * @binds 1 uniform: `shading.shade`, the sun, sky and fog
 * @binds 2 storage, 1 uniform: `shading.shade` with a table of point lights
 * @binds 3 storage, 1 uniform: `shading.shade` with a table of lights whose positions are on the
 * device, the table's two parts
 * @binds 1 uniform: `shading.shade` with `points.light` or `points.spot`, plus what the function
 * binds
 * @binds 0 storage: `shading.shade` with `points.candidates`, plus what their functions bind, 2
 * storage for a neighbour grid's `range` and `slot`
 * @binds 1 uniform: `shading.shade` with a shadow, the sun's light space and cascades, beside the
 * depth array and its comparison sampler
 * @binds 1 uniform: `shading.shade` with `pointShadow`, each shadow's light, layers and views,
 * beside their depth array and the comparison sampler
 * @owns 1 to 3 buffers, a sampler, targets, a cameras.layered, passes: the sun, sky and fog; with a
 * shadow, its light space, the views of its cascades, a comparison sampler, the depth array and
 * the passes that draw it; with `pointShadow`, the same for the lights' faces
 * @records `shadow.record` and `pointShadow.record` with what was added to them, before the passes
 * that shade
 * @param options.shadow the sun's shadow, with a depth pass per cascade
 * @param options.pointShadow shadows from `lighting.pointShadow` that `cast` gives to lights of
 * `points.table`, with a depth pass per face
 * @param options.points point lights from a table or a `'use gpu'` function. Every lit point visits
 * each slot up to the table's highest live one, or `count` with a function, unless `candidates`
 * names the slots that may reach it
 * @returns lighting you destroy
 */
export function create<const O = {}>(
  root: TgpuRoot,
  options?: Checked<
    O,
    Omit<Options, 'shadow' | 'pointShadow'> & {
      shadow?: O extends { shadow: SunShadowDefinition } ? SunShadowDefinition : ShadowOptions;
      pointShadow?: O extends { pointShadow: PointShadowDefinition }
        ? PointShadowDefinition
        : PointShadowOptions;
    }
  > &
    Options,
): LightingOf<O>;
export function create(root: TgpuRoot, options: Options = {}) {
  const hooks = options.shading ?? {};
  const points = options.points;
  if (points) validatePoints(points);
  const { table: given, light: lightAt, spot: spotAt, candidates, count } = points ?? {};
  const moving = given ? given.buffers.device !== undefined : false;
  const cones = given ? 'aim' in given.fields : spotAt !== undefined;
  if (options.pointShadow && !given) {
    throw new Error(
      'To use `pointShadow`, give `lighting.create` a `points.table`. Point shadows require lights placed by the CPU.',
    );
  }
  if (options.pointShadow && moving) {
    throw new Error(
      'Point shadows require lights placed by the CPU. The lights in `points.table` move on the device. For `pointShadow`, supply a table of `lighting.PointLight` or `lighting.SpotLight`.',
    );
  }
  // Allocate once every option checks out
  const initial = { ...defaults, ...options.settings };
  const settings = root.createUniform(LightSettings, initial);
  // The CPU copy that `patch` and `write` update; the shadow follows the sun direction in it
  const sunward = new Float32Array(settings.buffer.arrayBuffer, 0, 3);
  const sampler = options.shadow || options.pointShadow ? comparison(root) : undefined;
  const sunOptions =
    options.shadow && ('options' in options.shadow ? options.shadow.options : options.shadow);
  const shadow = sunOptions && createShadow(root, sunOptions, sunward, sampler);
  const sun = initial.sunDirection;
  if (shadow && sun) shadow.aim([sun[0], sun[1], sun[2]]);
  const pointOptions =
    options.pointShadow &&
    ('options' in options.pointShadow ? options.pointShadow.options : options.pointShadow);
  const lamps = pointOptions && createPointShadow(root, pointOptions, given as Lamps, sampler);

  const span = () => {
    'use gpu';
    return d.u32(count ?? 0);
  };
  const lightFrom = lightAt ?? spotAt;
  const tabled = given ? tables[(cones ? 2 : 0) + (moving ? 1 : 0)] : undefined;
  const source = lightFrom ? functionSource(lightFrom) : tabled?.source;
  const loops =
    source && (candidates || lightFrom)
      ? loopsOf(candidates ?? everySlot(span), source)
      : tabled?.loops;
  const spot = !cones ? undefined : spotAt ? functionCone(spotAt) : tabled?.cone;

  // Preserve hooks set on the pipeline unless the options override them, and drop the loops and
  // shadows of a lighting piped before this one
  const inject: Inject = (cfg) => {
    let lit = cfg
      .with(lightSettings, settings)
      .with(pointLights, loops?.reflected ?? null)
      .with(pointsArriving, loops?.arriving ?? null)
      .with(beams, spot ?? null)
      .with(shadowShape, null)
      .with(pointShadowing, null);
    if (hooks.reflect) lit = lit.with(reflect, hooks.reflect);
    if (hooks.ambient) lit = lit.with(ambient, hooks.ambient);
    if (hooks.fog) lit = lit.with(fogHook, hooks.fog);
    if (hooks.sunShadow) lit = lit.with(sunShadowHook, hooks.sunShadow);
    if (hooks.attenuation) lit = lit.with(attenuation, hooks.attenuation);

    if (shadow) lit = shadow.inject()(lit);
    if (lamps) lit = lamps.inject()(lit);
    return given ? given.inject()(lit) : lit;
  };

  const destroy = () => {
    shadow?.destroy();
    lamps?.destroy();
  };

  return {
    settings,
    ...(shadow && { shadow }),
    ...(lamps && { pointShadow: lamps }),

    inject: () => inject,

    async initAsync(compile = pipelines.compile) {
      await Promise.all([shadow?.initAsync(compile), lamps?.initAsync(compile)]);
    },

    destroy,
    [Symbol.dispose]: destroy,
  };
}

type Vec3 = readonly [number, number, number];

export interface PointShadowOptions {
  /**
   * Sets how many lights can cast a shadow at once, each with six layers of the map. Shading
   * compares each in-range light with every shadow. Default 1.
   */
  readonly count?: number;
  /**
   * Sets the width and height of each layer in texels, above twice the filter's reach: 2 for
   * filter 1, 3 for 4 and 4 for 9. Default 512.
   */
  readonly size?: number;
  /** Allows `setSize` when you share the map through `part`. Default false. */
  readonly resizable?: boolean;
  /**
   * Sets the number of comparisons per shaded point to 1, 4 or 9. Each comparison filters four
   * texels. Default 4.
   */
  readonly filter?: 1 | 4 | 9;
  /** Sets the depth format of the map. Default `'depth16unorm'`. */
  readonly format?: 'depth16unorm' | 'depth24plus' | 'depth32float';
  /**
   * Offsets depth written by caster pipelines to prevent self-shadowing. `constant` uses steps
   * of the depth format, and `slope` scales the depth slope. Default `{ constant: 2, slope: 2 }`.
   */
  readonly bias?: { readonly constant?: number; readonly slope?: number };
  /**
   * Moves a shaded point along its normal before comparison, in texels at its distance from the
   * light. Default 1.
   */
  readonly lift?: number;
  /**
   * Controls whether `record` draws the shadows in the current frame. When false, it records no
   * pass and shading treats every point as lit. The map and pipelines stay allocated. Default
   * always.
   * @cpu
   */
  readonly enabled?: () => boolean;
}

/** Chooses the lights that draw this frame, for `prepare` or `record`. */
export interface PointShadowPrepareOptions {
  /**
   * Chooses which cast lights draw their layers this frame. A light it skips keeps the layers it
   * drew last, so a still light over still casters can skip until something it sees moves. A
   * light still draws when it gains a shadow, when its row moves, turns or changes range, after
   * `setSize` and after a frame with `enabled` false. Layers count as drawn once their frame
   * submits, so a light recorded into an encoder alone draws on every `record` until `setSize`.
   * Default every light.
   * @cpu
   */
  readonly redraw?: (light: RowId) => boolean;
}

/** Configures one frame's `record`. */
export interface PointShadowRecordOptions
  extends Omit<passes.BeginOptions<never>, 'layer'>, PointShadowPrepareOptions {}

/**
 * The shadows of the point and spot lights that `cast` picks: depth from each light, six layers
 * per shadow. Use `light.pointShadow.add(renderer)` to build caster pipelines with depth bias, and
 * `record` to draw them each frame.
 */
export interface PointShadow extends ShadowPasses {
  /** Gives the number of shadows, each six layers of the map. */
  readonly count: number;
  /** Gives the width and height of each layer of the map in texels. */
  readonly size: number;
  /**
   * Gives a shadow to each light in `lights`, ids in the lighting's table, at most `count`. A light
   * that already casts keeps its shadow, a light left out frees its own, and a new one takes a free
   * shadow, so casting the same lights again writes nothing. A spot whose outer half-angle is at
   * most 60° draws one layer along its aim, and a wider spot or a point light draws six faces. A
   * light of no range or with a cone of no width draws nothing and shadows nothing. Throws for
   * more lights than `count`.
   */
  cast(lights: readonly RowId[]): void;
  /**
   * Chooses the layers that draw this frame before `renderer.cull`, which then culls only those:
   * the layers of each light `redraw` picks, and of a narrow spot only its one. The next `record`
   * draws exactly these and ignores its own `redraw`. Call it after `cast`, in the frame that
   * records: a change before that `record`, such as `cast` or `setSize`, drops the choice. Without
   * it, culling covers every layer.
   */
  prepare(options?: PointShadowPrepareOptions): void;
  /**
   * Places each shadow at its light from the table's CPU rows, then clears and draws the layers of
   * each shadowed light that `redraw` picks with the casters built by `add`, a depth pass per
   * layer. Call this while recording each frame, before drawing shaded surfaces. A removed light
   * frees its shadow. A frame that draws no layer writes a timer's timestamps from an empty
   * compute pass.
   */
  record(
    frame: Frame | TgpuCommandEncoder,
    casters: Drawn | readonly Drawn[],
    options?: PointShadowRecordOptions,
  ): void;
}

export interface PointShadowDefinition<S extends PointShadow = PointShadow> {
  readonly options: PointShadowOptions;
  create(root: TgpuRoot, table: Lamps): S;
}

/**
 * Places one point or spot light's shadow: a view-projection per face, the light's slot, the
 * shadow's first layer and face count, and its texel sizes.
 */
const LightShadow = /* @__PURE__ */ d.struct({
  views: /* @__PURE__ */ d.arrayOf(d.mat4x4f, 6),
  /** Holds the slot of the light casting this shadow, or `NO_SLOT`. */
  slot: d.u32,
  first: d.u32,
  /** Holds 6 for a cube of faces and 1 for a narrow spot. */
  faces: d.u32,
  /** Holds one texel's width in texture coordinates. */
  texel: d.f32,
  /** Holds one texel's width in world units per unit of distance from the light. */
  spread: d.f32,
});

/** Marks a shadow cast by no light. */
const NO_SLOT = 0xffffffff;

const FACES = 6;
const UNSET: PointShadowRecordOptions = Object.freeze({});
/** The cube faces, `+x, -x, +y, -y, +z, -z`, each with an up direction off its axis. */
const AXES: readonly (readonly [Vec3, Vec3])[] = [
  [
    [1, 0, 0],
    [0, 1, 0],
  ],
  [
    [-1, 0, 0],
    [0, 1, 0],
  ],
  [
    [0, 1, 0],
    [0, 0, -1],
  ],
  [
    [0, -1, 0],
    [0, 0, 1],
  ],
  [
    [0, 0, 1],
    [0, 1, 0],
  ],
  [
    [0, 0, -1],
    [0, 1, 0],
  ],
];
/** Up directions for a spot's single layer, unless it points almost straight up or down. */
const UP: Vec3 = [0, 1, 0];
const SIDEWAYS: Vec3 = [0, 0, -1];
/** Spots at most this wide, as the cosine of their outer half-angle, draw one layer. */
const NARROW = 0.5;
/** Near is this share of a light's range. */
const NEAR = 0.02;
const STRIDE = /* @__PURE__ */ d.sizeOf(LightShadow) / 4;
const MATRIX = /* @__PURE__ */ d.sizeOf(d.mat4x4f) / 4;
/** Where the views, slot, first layer, face count, texel and spread sit in each `LightShadow`. */
const VIEWS = /* @__PURE__ */ d.memoryLayoutOf(LightShadow, (shadow) => shadow.views).offset / 4;
const SLOT = /* @__PURE__ */ d.memoryLayoutOf(LightShadow, (shadow) => shadow.slot).offset / 4;
const FIRST = /* @__PURE__ */ d.memoryLayoutOf(LightShadow, (shadow) => shadow.first).offset / 4;
const COUNT = /* @__PURE__ */ d.memoryLayoutOf(LightShadow, (shadow) => shadow.faces).offset / 4;
const TEXEL = /* @__PURE__ */ d.memoryLayoutOf(LightShadow, (shadow) => shadow.texel).offset / 4;
const SPREAD = /* @__PURE__ */ d.memoryLayoutOf(LightShadow, (shadow) => shadow.spread).offset / 4;

const IDENTITY = /* @__PURE__ */ mat4.identity();
/** Puts every point behind the eye, so culling keeps nothing in an unused layer. */
const NOWHERE = /* @__PURE__ */ new Float32Array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1]);

const faceOf = (away: d.v3f, faces: number) => {
  'use gpu';
  if (faces < 2) return d.u32(0);
  const a = std.abs(away);
  if (a.x >= a.y && a.x >= a.z) return std.select(d.u32(1), d.u32(0), away.x > 0);
  if (a.y >= a.z) return std.select(d.u32(3), d.u32(2), away.y > 0);
  return std.select(d.u32(5), d.u32(4), away.z > 0);
};

/** A table of lights the CPU places, with or without cones. */
type Lamps = PointLights | SpotLights;

/**
 * Reads lights from the CPU rows of a point or spot table into one scratch lamp: position and
 * range from either, and the cone from a spot table alone.
 */
const lampsOf = (table: Lamps) => {
  // A spot row holds every field of a point row, so both read positions and ranges alike
  const points = table as Table<typeof PointLight>;
  const spots = 'aim' in table.fields ? (table as Table<typeof SpotLight>) : undefined;
  const ramp = d.vec2f();
  const lamp = {
    position: d.vec3f(),
    aim: d.vec3f(),
    range: 0,
    /** Holds the cosine of the cone's outer half-angle, or -1 for light in every direction. */
    edge: -1,
  };
  return {
    has: (id: RowId) => points.has(id as RowId<typeof PointLight>),
    /** Throws for an id that names no live light in the table. */
    slotOf: (id: RowId) => points.slotOf(id as RowId<typeof PointLight>),
    read(id: RowId) {
      points.fields.position.get(id as RowId<typeof PointLight>, lamp.position);
      lamp.range = points.fields.range.get(id as RowId<typeof PointLight>);
      lamp.edge = -1;
      if (!spots) return lamp;
      spots.fields.aim.get(id as RowId<typeof SpotLight>, lamp.aim);
      spots.fields.cone.get(id as RowId<typeof SpotLight>, ramp);
      // glTF's offset is `-cos(outer) * scale`, and a scale of 0 lights every direction
      if (ramp.x > 0) lamp.edge = -ramp.y / ramp.x;
      return lamp;
    },
  };
};

/**
 * Describes point and spot shadows for `lighting.create`, which gives up to `count` lights of its
 * `points.table` a shadow each as `light.pointShadow`. The lighting checks `count` and `size` when
 * it makes them.
 *
 * @param options the shadows' count, layer size, filter and depth format
 * @returns a definition to give `lighting.create` as `pointShadow`
 */
export function pointShadow<const O extends PointShadowOptions = {}>(
  options: O = {} as O,
): PointShadowDefinition<PointShadow & Sized<O>> {
  return {
    options,
    create: (root, table) => createPointShadow(root, options, table) as PointShadow & Sized<O>,
  };
}

/** Creates the point and spot shadows' passes and the injection that fills their shading. */
function createPointShadow(
  root: TgpuRoot,
  options: PointShadowOptions,
  table: Lamps,
  sampler = comparison(root),
) {
  const {
    count = 1,
    filter = 4,
    format = 'depth16unorm',
    bias = {},
    lift = 1,
    enabled = () => true,
  } = options;
  checkFilter(filter, lift);
  // Six layers a shadow in one map, and its placement in one uniform array
  const { maxTextureArrayLayers, maxUniformBufferBindingSize } = root.device.limits;
  const most = Math.min(
    Math.floor(maxTextureArrayLayers / FACES),
    Math.floor(maxUniformBufferBindingSize / d.sizeOf(LightShadow)),
  );
  if (!(Number.isInteger(count) && count >= 1 && count <= most)) {
    throw new RangeError(
      `A point shadow's count is a whole number from 1 to ${most}, got ${count}.`,
    );
  }
  const side = Math.sqrt(filter);
  // A face covers 90° plus the filter's reach, so a filter at its edge stays inside it
  const margin = (side + 1) / 2;
  const layers = count * FACES;
  const fits = (size: number) => {
    if (size <= 2 * margin) {
      throw new RangeError(
        `A point shadow's size is above ${2 * margin} texels with filter ${filter}, got ${size}.`,
      );
    }
  };
  const initial = options.size ?? 512;
  fits(initial);
  const lamps = lampsOf(table);
  /**
   * The layers that draw, which culling and recording follow while `selected`: picked by `prepare`
   * for the next `record`, or by `record` itself. Culling covers every layer otherwise.
   */
  const picked = new Uint8Array(layers);
  let selected = false;
  /** Set when the shadows change after `prepare`, so `record` picks again and confirms nothing. */
  let unsure = false;

  const layered = depthLayers(root, {
    size: initial,
    layers,
    format,
    bias,
    enabled,
    active: (layer) => !selected || picked[layer] === 1,
    label: 'point shadow',
    resizable: options.resizable ?? false,
    name: 'pointShadowMap',
  });
  const { part, views, into } = layered;
  const Shadows = d.arrayOf(LightShadow, count);
  const uniform = root.createUniform(Shadows);

  const written = new ArrayBuffer(d.sizeOf(Shadows));
  const next = new ArrayBuffer(written.byteLength);
  const floats = new Float32Array(next);
  const words = new Uint32Array(next);
  const before = new Uint32Array(written);

  const casting: (RowId | undefined)[] = Array.from({ length: count }, () => undefined);
  const faces = new Uint32Array(count);
  let covering = true;
  /**
   * The light whose depth each shadow's layers hold and the placement it was drawn from, kept once
   * the frame that drew them submits.
   */
  const drawn: (RowId | undefined)[] = Array.from({ length: count }, () => undefined);
  const drawnFrom = new Uint32Array(words.length);
  /** The shadows recorded into a frame's encoder since the placement last changed. */
  const pending = new Uint8Array(count);
  /** The shadows recorded into an encoder alone, which may submit after any later frame. */
  const raw = new Uint8Array(count);

  const forward = new Float32Array(3);
  const target = new Float32Array(3);
  const up = new Float32Array(3);
  const view = new Float32Array(16);
  const projection = new Float32Array(16);
  const viewProjection = new Float32Array(16);

  const free = (k: number) => {
    casting[k] = undefined;
    drawn[k] = undefined;
    faces[k] = 0;
  };

  /** Whether shadow `k`'s layers hold its light as placed now, drawn since it was given. */
  const current = (k: number) => {
    if (drawn[k] !== casting[k]) return false;
    for (let i = k * STRIDE; i < (k + 1) * STRIDE; i++) {
      if (drawnFrom[i] !== words[i]) return false;
    }
    return true;
  };

  /** Drops what was recorded but not yet submitted, and a selection culling may have followed. */
  const moved = () => {
    pending.fill(0);
    if (!selected) return;
    selected = false;
    unsure = true;
  };

  const forget = () => {
    drawn.fill(undefined);
    moved();
  };

  /** Keeps the shadows recorded into the encoder that just submitted, drawn from `words`. */
  const confirm = (outcome: Outcome = 'submitted') => {
    for (let k = 0; k < count; k++) {
      if (!pending[k]) continue;
      pending[k] = 0;
      if (raw[k] || outcome === 'discarded') continue;
      drawn[k] = casting[k];
      for (let i = k * STRIDE; i < (k + 1) * STRIDE; i++) drawnFrom[i] = words[i];
    }
  };

  /**
   * Writes shadow `k`'s faces from the CPU row of its light, and returns false, writing nothing,
   * for a light that lights nothing: no range, or a cone of no width.
   */
  const place = (k: number, id: RowId) => {
    const { size } = layered;
    const { position, aim, range, edge } = lamps.read(id);
    if (!(range > 0 && range < Infinity) || !(edge < 1)) return false;
    const narrow = edge >= NARROW && vec3.length(aim) > 0;
    const used = narrow ? 1 : FACES;
    const tangent = narrow ? Math.sqrt(1 - edge * edge) / edge : 1;
    const half = tangent * (size / (size - 2 * margin));
    mat4.perspective(2 * Math.atan(half), 1, range * NEAR, range, projection);

    const at = k * STRIDE;
    for (let f = 0; f < FACES; f++) {
      const layer = k * FACES + f;
      if (f >= used) {
        views.write(layer, IDENTITY, NOWHERE);
        continue;
      }
      if (narrow) {
        vec3.normalize(aim, forward);
        vec3.copy(Math.abs(forward[1]) > 0.99 ? SIDEWAYS : UP, up);
      } else {
        vec3.copy(AXES[f][0], forward);
        vec3.copy(AXES[f][1], up);
      }
      vec3.add(position, forward, target);
      mat4.lookAt(position, target, up, view);
      views.write(layer, view, projection);
      floats.set(mat4.multiply(projection, view, viewProjection), at + VIEWS + f * MATRIX);
    }
    words[at + SLOT] = lamps.slotOf(id);
    words[at + FIRST] = k * FACES;
    words[at + COUNT] = used;
    floats[at + TEXEL] = 1 / size;
    floats[at + SPREAD] = (2 * half) / size;
    faces[k] = used;
    return true;
  };

  const write = () => {
    for (let k = 0; k < count; k++) {
      const id = casting[k];
      if (id !== undefined && !lamps.has(id)) free(k);
      const held = casting[k];
      if (held !== undefined && covering && place(k, held)) continue;
      words[k * STRIDE + SLOT] = NO_SLOT;
      faces[k] = 0;
      for (let f = 0; f < FACES; f++) views.write(k * FACES + f, IDENTITY, NOWHERE);
    }

    let same = true;
    for (let i = 0; i < words.length; i++) same &&= words[i] === before[i];
    if (same) return;
    before.set(words);
    uniform.buffer.write(written);
    moved();
  };

  const shadowedAt = (point: Point, toLight: d.v3f, distance: number, k: number) => {
    'use gpu';
    const spread = uniform.$[k].spread;
    const shown = uniform.$[k].faces;
    const lifted = point.position + point.normal * (distance * spread * lift);
    const face = faceOf(lifted - (point.position + toLight * distance), shown);
    const clip = uniform.$[k].views[face] * d.vec4f(lifted, 1);
    if (clip.w <= 0) return d.f32(1);
    const depth = clip.z / clip.w;
    if (depth > 1) return d.f32(1);

    const uv = (clip.xy / clip.w) * d.vec2f(0.5, -0.5) + 0.5;
    const layer = uniform.$[k].first + face;
    return pcf(side)(layered.depth, uv, layer, depth, uniform.$[k].texel);
  };

  const pointShadowed = (point: Point, toLight: d.v3f, distance: number, slot: number) => {
    'use gpu';
    for (const k of tgpu.unroll(std.range(count))) {
      if (uniform.$[k].slot === d.u32(slot)) return shadowedAt(point, toLight, distance, k);
    }
    return d.f32(1);
  };

  const inject: Inject = (cfg) =>
    cfg.with(pointShadowing, pointShadowed).with(shadowSampler, () => sampler.$);

  /** Places the shadows and picks the layers that draw. */
  const choose = (redraw: PointShadowPrepareOptions['redraw']) => {
    covering = enabled();
    write();
    // A frame without shadows leaves maps that casters may have moved past since
    if (!covering) forget();

    for (let k = 0; k < count; k++) {
      const draws = faces[k] > 0 && (!current(k) || !redraw || redraw(casting[k]!));
      for (let f = 0; f < FACES; f++) picked[k * FACES + f] = draws && f < faces[k] ? 1 : 0;
    }
  };

  const recording = {
    clear: true as boolean | readonly never[],
    timestampWrites: undefined as TimestampWrites | undefined,
  };
  const handle: PointShadow = {
    count,

    get size() {
      return layered.size;
    },

    inject: () => inject,

    add(drawing: never): Drawn {
      return layered.add(drawing);
    },

    cast(ids: readonly RowId[]) {
      if (ids.length > count) {
        throw new RangeError(
          `The lighting has ${count} point shadows, so ${ids.length} lights can't cast at once.`,
        );
      }
      // Indexed loops keep a call each frame free of allocations
      for (let i = 0; i < ids.length; i++) lamps.slotOf(ids[i]);
      let changed = false;
      for (let k = 0; k < count; k++) {
        const held = casting[k];
        if (held !== undefined && !ids.includes(held)) {
          free(k);
          changed = true;
        }
      }
      for (let i = 0; i < ids.length; i++) {
        const id = ids[i];
        if (casting.includes(id)) continue;
        casting[casting.indexOf(undefined)] = id;
        changed = true;
      }
      if (changed) write();
    },

    prepare(given: PointShadowPrepareOptions = UNSET) {
      choose(given.redraw);
      selected = true;
      unsure = false;
    },

    record(
      frame: Frame | TgpuCommandEncoder,
      casters: Drawn | readonly Drawn[],
      given: PointShadowRecordOptions = UNSET,
    ) {
      if (!selected) choose(given.redraw);
      const framed = 'encoder' in frame;
      const kept = framed && !unsure;
      unsure = false;
      if (!covering) {
        selected = false;
        if (given.timestampWrites) untimedFrame(frame, given.timestampWrites);
        return;
      }

      // Layers about to be overwritten hold nothing usable until their encoder submits
      for (let k = 0; k < count; k++) {
        if (!picked[k * FACES]) continue;
        drawn[k] = undefined;
        if (!framed) raw[k] = 1;
        else if (kept) pending[k] = 1;
      }
      if (kept) onSettle(frame, confirm);

      recording.clear = given.clear ?? true;
      recording.timestampWrites = given.timestampWrites;
      selected = true;
      try {
        into.record(frame, casters, recording);
      } finally {
        selected = false;
      }
    },

    ...(part && {
      part,
      setSize(nextSize: number) {
        fits(nextSize);
        if (!layered.resize(nextSize)) return;
        forget();
        // An encoder recorded before draws into the map it replaced
        raw.fill(0);
        write();
      },
    }),

    get enabled() {
      return into.enabled;
    },

    layers,

    initAsync: (compile: pipelines.Compile = pipelines.compile) => into.initAsync(compile),

    destroy: layered.destroy,

    [Symbol.dispose]: layered.destroy,
  };

  write();

  return handle;
}
