import { type Checked, type Inject } from '../inject.ts';
import { type Candidates } from '../grid.ts';
import { define, type Table } from '../table.ts';
import { d, std, type TgpuRoot, type TgpuUniform } from 'typegpu';
import {
  beams,
  LightSettings,
  lightSettings,
  Light,
  pointLightFields,
  pointShadowing,
  shadowShape,
  type Lights,
  moreLights,
  Spot,
  spotLightFields,
} from './shared.ts';
import {
  createShadow,
  type Cascades,
  type Shadow,
  type ShadowOptions,
  type SunShadow,
} from './shadow.ts';
import {
  createPointShadow,
  type LampTable,
  type PointShadow,
  type PointShadowOptions,
} from './pointShadow.ts';
import { comparison, type Resizable } from './shadowMap.ts';
import * as pipelines from '../pipelines.ts';
import {
  ambient,
  attenuation,
  beam,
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

export { Light, Spot, type Lights } from './shared.ts';
export { fitSlices } from './shadow.ts';
export type {
  PointShadow,
  PointShadowOptions,
  PointShadowPrepareOptions,
  PointShadowRecordOptions,
} from './pointShadow.ts';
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
  /**
   * Adds other kinds of light, such as an `areaLights.create` gives or your own `reflected`
   * function. Default none.
   */
  readonly lights?: readonly Lights[];
  /** Enables and configures the shadow from the sun. Default none. */
  readonly shadow?: ShadowOptions;
  /**
   * Gives up to `count` point or spot lights a shadow each, which `light.pointShadow.cast` assigns.
   * Needs `points.table` of lights the CPU places, not a moving one. Default none.
   */
  readonly pointShadow?: PointShadowOptions;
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

/**
 * Creates a sun shadow of its own, for a pipeline that shades without this lighting or for a second
 * sun. Fill a pipeline with its `inject()` and read it with `shading.sunShadowed`. Piped after a
 * lighting's `inject()`, it replaces that lighting's shadow. Turn it with `aim`.
 *
 * @param options as the lighting's `shadow` takes them
 * @returns a shadow you record each frame and destroy
 */
export function sunShadow<const O = {}>(
  root: TgpuRoot,
  options?: Checked<O, ShadowOptions> & ShadowOptions,
): SunOf<O>;
export function sunShadow(root: TgpuRoot, options: ShadowOptions = {}) {
  const { x, y, z } = defaults.sunDirection;
  const shadow = createShadow(root, options, new Float32Array(3), comparison(root));
  shadow.aim([x, y, z]);
  return shadow;
}

/**
 * Creates the shadows of a table's lights apart from a lighting, for a light loop of your own. Fill
 * a pipeline with its `inject()` and read it with `shading.lampShadowed`.
 *
 * @param lights a table of `PointLight` or `SpotLight`, placed from the CPU
 * @param options as the lighting's `pointShadow` takes them
 * @returns shadows you record each frame and destroy
 */
export function pointShadow<const O = {}>(
  root: TgpuRoot,
  lights: LampTable,
  options?: Checked<O, PointShadowOptions> & PointShadowOptions,
): PointShadow & Sized<O>;
export function pointShadow(
  root: TgpuRoot,
  lights: LampTable,
  options: PointShadowOptions = {},
): PointShadow {
  return createPointShadow(root, options, lights, comparison(root));
}

/** This lighting includes `shadow` and `pointShadow` when the options enable them. */
export type LightingOf<O> = Lighting &
  (O extends { shadow: infer S } ? { readonly shadow: SunOf<S> } : {}) &
  (O extends { pointShadow: infer P } ? { readonly pointShadow: PointShadow & Sized<P> } : {});

/** A lighting whose sun casts a shadow, from one map or from cascades. */
export type Shadowed = Lighting & { readonly shadow: SunShadow };

/** A lighting whose point or spot lights cast shadows. */
export type PointShadowed = Lighting & { readonly pointShadow: PointShadow };

type PointTable = Pick<
  typeof PointLight,
  'span' | 'alive' | 'position' | 'intensity' | 'color' | 'range'
>;
type SpotTable = PointTable & Pick<typeof SpotLight, 'aim' | 'cone'>;

/** Reads point and spot lights by slot, from a table or a function. */
interface Lamps {
  /** Returns a light's position and, in w, its range. */
  readonly reach: (slot: number) => d.v4f;
  /** Tests a slot whose range reaches the point. Without it, every such slot is live. */
  readonly live?: (slot: number) => boolean;
  /** Returns a light's colour and, in w, its intensity. */
  readonly glow: (slot: number) => d.v4f;
  /** Returns the share of a light's cone towards `-toLight`, where lights have cones. */
  readonly cone: ((toLight: d.v3f, slot: number) => number) | null;
}

/** Candidates whose index is the slot when they have no `slot`. */
type Slots = Omit<Candidates, 'slot'> & Partial<Pick<Candidates, 'slot'>>;

const lampsIn = (rows: PointTable | SpotTable): Lamps => {
  const lightReach = (slot: number) => {
    'use gpu';
    return d.vec4f(rows.position(slot), rows.range(slot));
  };
  const lightGlow = (slot: number) => {
    'use gpu';
    return d.vec4f(rows.color(slot), rows.intensity(slot));
  };
  if (!('aim' in rows)) return { reach: lightReach, live: rows.alive, glow: lightGlow, cone: null };
  const spotCone = (toLight: d.v3f, slot: number) => {
    'use gpu';
    return beam(toLight, rows.aim(slot), rows.cone(slot));
  };
  // Empty slots retain light data, so a passing range test must also check the live bit
  return { reach: lightReach, live: rows.alive, glow: lightGlow, cone: spotCone };
};

// The compiler merges the calls when several results are needed
const lampsFrom = ({ light, spot }: LightPoints | SpotPoints): Lamps => {
  const lightAt: (slot: number) => Light = (light ?? spot)!;
  const lightReach = (slot: number) => {
    'use gpu';
    const lamp = lightAt(slot);
    return d.vec4f(lamp.position, lamp.range);
  };
  const lightGlow = (slot: number) => {
    'use gpu';
    const lamp = lightAt(slot);
    return d.vec4f(lamp.color, lamp.intensity);
  };
  if (!spot) return { reach: lightReach, glow: lightGlow, cone: null };
  const spotCone = (toLight: d.v3f, slot: number) => {
    'use gpu';
    const lamp = spot(slot);
    return beam(toLight, lamp.aim, lamp.cone);
  };
  return { reach: lightReach, glow: lightGlow, cone: spotCone };
};

/**
 * Sums the lights that reach a point, reflected by a material or as they arrive. The range test must
 * surround `reflect` so out-of-range lights skip reflection even if the compiler flattens the loop.
 * Colour and intensity load only for a light whose share is above 0.
 */
const sumOf = (slots: Slots, lamps: Lamps, reflects: boolean) => {
  const { ranges, range: rangeOf, slot: slotOf } = slots;
  const { reach: reachOf, live, glow: glowOf } = lamps;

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

const lightsOf = (slots: Slots, lamps: Lamps): Lights => {
  const arriving = sumOf(slots, lamps, false);
  return {
    reflected: sumOf(slots, lamps, true),
    arriving: (point) => {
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

// Every lighting over the same kind of table shares one loop
const tables = /* @__PURE__ */ [PointLight, MovingPointLight, SpotLight, MovingSpotLight].map(
  (rows) => {
    const lamps = lampsIn(rows);
    return { lamps, lights: lightsOf(everySlot(rows.span), lamps) };
  },
);

/** Returns what reads the lights of `points`, and their sums. */
const readerOf = (points: PointsOptions) => {
  const { table: given, candidates, count = 0 } = points;
  const kind = given && ('aim' in given.fields ? 2 : 0) + (given.buffers.device ? 1 : 0);
  if (kind !== undefined && !candidates) return tables[kind];
  const lamps = kind !== undefined ? tables[kind].lamps : lampsFrom(points as LightPoints);
  const span = () => {
    'use gpu';
    return d.u32(count);
  };
  return { lamps, lights: lightsOf(candidates ?? everySlot(span), lamps) };
};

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
 * @param options.pointShadow shadows that `cast` gives to lights of
 * `points.table`, with a depth pass per face
 * @param options.points point lights from a table or a `'use gpu'` function. Every lit point visits
 * each slot up to the table's highest live one, or `count` with a function, unless `candidates`
 * names the slots that may reach it
 * @returns lighting you destroy
 */
export function create<const O = {}>(
  root: TgpuRoot,
  options?: Checked<O, Options> & Options,
): LightingOf<O>;
export function create(root: TgpuRoot, options: Options = {}) {
  const hooks = options.shading ?? {};
  const points = options.points;
  if (points) validatePoints(points);
  const given = points?.table;
  if (options.pointShadow && !given) {
    throw new Error(
      'To use `pointShadow`, give `lighting.create` a `points.table`. Point shadows require lights placed by the CPU.',
    );
  }
  if (options.pointShadow && given?.buffers.device) {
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
  const shadow = options.shadow && createShadow(root, options.shadow, sunward, sampler!);
  const sun = initial.sunDirection;
  if (shadow && sun) shadow.aim([sun[0], sun[1], sun[2]]);
  const lamps =
    options.pointShadow &&
    createPointShadow(root, options.pointShadow, given as LampTable, sampler!);

  const read = points && readerOf(points);
  const lights = [...(read ? [read.lights] : []), ...(options.lights ?? [])];

  // Preserve hooks set on the pipeline unless the options override them, and drop the loops and
  // shadows of a lighting piped before this one
  const inject: Inject = (cfg) => {
    let lit = cfg
      .with(lightSettings, settings)
      .with(moreLights, lights)
      .with(beams, read?.lamps.cone ?? null)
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
