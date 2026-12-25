import { type Checked, type Inject } from '../inject.ts';
import { type Candidates } from '../grid.ts';
import { define, type Table } from '../table.ts';
import { d, std, tgpu, type TgpuGenericFn, type TgpuRoot, type TgpuUniform } from 'typegpu';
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
import type { PointShadow } from './pointShadow.ts';
import type { Sized } from './shadowMap.ts';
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
export {
  pointShadow,
  type Lamp,
  type LampsBySlot,
  type PointShadow,
  type PointShadowOptions,
  type PointShadowRecordOptions,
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
  /**
   * Adds lights beside the sun: `lighting.points` of each table of lamps, what `areaLights.create`
   * gives, or your own `reflected` function. Default none.
   */
  readonly lights?: readonly Lights[];
  /** Enables and configures the shadow from the sun. Default none. */
  readonly shadow?: ShadowOptions;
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
  /**
   * Fills the shading hooks and resources for pipelines created from the configuration you pipe
   * it into.
   */
  inject(): Inject;
  /** Compiles the pipelines of its shadow. Resolves at once without one. */
  initAsync(compile?: pipelines.Compile): Promise<void>;
  /** Destroys the shadow's map and the casters added to it. */
  destroy(): void;
}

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
  const shadow = createShadow(root, options, new Float32Array(3));
  shadow.aim([x, y, z]);
  return shadow;
}

/** This lighting includes `shadow` when the options enable it. */
export type LightingOf<O> = Lighting &
  (O extends { shadow: infer S } ? { readonly shadow: SunOf<S> } : {});

/** A lighting whose sun casts a shadow, from one map or from cascades. */
export type Shadowed = Lighting & { readonly shadow: SunShadow };

type PointMembers = Pick<
  typeof PointLight,
  'span' | 'alive' | 'position' | 'intensity' | 'color' | 'range'
>;

/**
 * The rows `points` reads, from a table or a view of one. Any definition with the fields of
 * `PointLight` works, and the fields of `SpotLight` give each light a cone.
 */
export interface LightRows {
  readonly gpu: PointMembers | (PointMembers & Pick<typeof SpotLight, 'aim' | 'cone'>);
}

/** Point lights that a `'use gpu'` function returns by slot. Attach its fills with `pipe`. */
export interface LightsBySlot {
  /** Returns the light at a slot. A light with range 0 lights nothing. @gpu */
  readonly light: (slot: number) => Light;
  /** Sets how many slots, from 0, every lit point visits. Required unless `candidates` names them. */
  readonly count?: number;
}

/** Spot lights that a `'use gpu'` function returns by slot. Attach its fills with `pipe`. */
export interface SpotsBySlot {
  /** Returns the spot light at a slot, whose `cone` comes from `lighting.cone`. @gpu */
  readonly spot: (slot: number) => Spot;
  /** Sets how many slots, from 0, every lit point visits. Required unless `candidates` names them. */
  readonly count?: number;
}

export interface PointsOptions {
  /**
   * Limits the loop to lights that may reach each shaded point, such as the slots a neighbour grid
   * finds. Each light still contributes only within its range. Default every live slot, or `count`
   * with a function.
   */
  readonly candidates?: Candidates;
  /**
   * Shadows these lights with what `lighting.pointShadow` made for their table, or for a function of
   * the same slots. Default none.
   */
  readonly shadow?: PointShadow | PointShadow<number>;
}

/** The lights `points` gives, whose functions also take fills of their own with `with` and `pipe`. */
export interface Points extends Lights {
  readonly reflected: TgpuGenericFn<Lights['reflected']>;
  readonly arriving: TgpuGenericFn<NonNullable<Lights['arriving']>>;
}

/** Reads point and spot lights by slot, from a table or a function. */
interface Lamps {
  /** Returns the first slot past the lights, or is undefined where only candidates name them. */
  readonly span: (() => number) | undefined;
  /** Returns a light's position and, in w, its range. */
  readonly reach: (slot: number) => d.v4f;
  /** Tests a slot whose range reaches the point. Without it, every such slot is live. */
  readonly live?: (slot: number) => boolean;
  /** Returns a light's colour and, in w, its intensity. */
  readonly glow: (slot: number) => d.v4f;
  /** Returns the share of a light's cone towards `-toLight`, where lights have cones. */
  readonly cone: ((toLight: d.v3f, slot: number) => number) | null;
}

const lampsIn = (rows: LightRows['gpu']): Lamps => {
  const lightReach = (slot: number) => {
    'use gpu';
    return d.vec4f(rows.position(slot), rows.range(slot));
  };
  const lightGlow = (slot: number) => {
    'use gpu';
    return d.vec4f(rows.color(slot), rows.intensity(slot));
  };
  // Empty slots retain light data, so a passing range test must also check the live bit
  const lamps = { span: rows.span, reach: lightReach, live: rows.alive, glow: lightGlow };
  if (!('aim' in rows)) return { ...lamps, cone: null };
  const spotCone = (toLight: d.v3f, slot: number) => {
    'use gpu';
    return beam(toLight, rows.aim(slot), rows.cone(slot));
  };
  return { ...lamps, cone: spotCone };
};

// The compiler merges the calls when several results are needed
const lampsFrom = (given: LightsBySlot | SpotsBySlot): Lamps => {
  const { count } = given;
  const spotAt = 'spot' in given ? given.spot : undefined;
  const lightAt: (slot: number) => Light = 'spot' in given ? given.spot : given.light;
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
  const counted = () => {
    'use gpu';
    return d.u32(count);
  };
  const span = count === undefined ? undefined : counted;
  const lamps = { span, reach: lightReach, glow: lightGlow };
  if (!spotAt) return { ...lamps, cone: null };
  const spotCone = (toLight: d.v3f, slot: number) => {
    'use gpu';
    const lamp = spotAt(slot);
    return beam(toLight, lamp.aim, lamp.cone);
  };
  return { ...lamps, cone: spotCone };
};

/** Candidates whose index is the slot when they have no `slot`. */
type Slots = Omit<Candidates, 'slot'> & Partial<Pick<Candidates, 'slot'>>;

const everySlot = (span: () => number): Slots => {
  const allSlots = (_position: d.v3f, _r: number) => {
    'use gpu';
    return Span({ first: 0, count: span() });
  };
  return { ranges: 1, range: allSlots };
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

/**
 * Makes a table of point or spot lights an entry of a lighting's `lights`, beside those of other
 * tables. Every lit point visits each slot up to the table's highest live one, unless `candidates`
 * names the slots that may reach it.
 *
 * Its `reflected` and `arriving` read nothing from the lighting, so a shader without one can call
 * them. They use the pipeline's `shading.reflect` and `shading.attenuation`, or those you fill in
 * them, as in `lamps.reflected.with(shading.attenuation, soft)`.
 *
 * @param source a table of `PointLight`, `MovingPointLight`, `SpotLight` or `MovingSpotLight`,
 * which you flush and destroy, or a `'use gpu'` function of the slot with its `count`
 * @returns lights for `lighting.create`, or for a shader of your own
 */
export function points(
  source: LightRows | LightsBySlot | SpotsBySlot,
  options: PointsOptions = {},
): Points {
  const { candidates, shadow } = options;
  const lamps = 'gpu' in source ? lampsIn(source.gpu) : lampsFrom(source);
  const slots = candidates ?? (lamps.span && everySlot(lamps.span));
  if (!slots) {
    throw new Error('`lighting.points` requires `count` or `candidates` with a light function.');
  }
  // Shadows find their lights by slot, so another table's would darken the wrong ones
  if (shadow && 'fields' in shadow.lights && shadow.lights !== source) {
    throw new Error('`lighting.points`: this `shadow` was made for the lights of another table.');
  }
  // Each source has slots of its own, so its cones and shadows fill its loop alone
  const own: Inject = (cfg) => {
    const alone = cfg.with(beams, lamps.cone).with(pointShadowing, null);
    return shadow ? shadow.inject()(alone) : alone;
  };
  const sum = sumOf(slots, lamps, false);
  const arriving = (point: Point) => {
    'use gpu';
    return sum(Material(), point);
  };
  return {
    reflected: tgpu.fn(sumOf(slots, lamps, true)).pipe(own),
    arriving: tgpu.fn(arriving).pipe(own),
  };
}

/**
 * Creates lighting with a sun, sky and fog, which adds the `lights` you give it and can cast a
 * shadow from the sun. Pipe its injection into each pipeline that uses it.
 *
 * @injects hook the shading hooks its options name: `reflect`, `ambient`, `fog`, `sunShadow` and
 * `attenuation`
 * @injects definition the sun, sky and fog, the shadow and the lights, which `shading` reads
 * @binds 1 uniform: `shading.shade`, the sun, sky and fog
 * @binds 2 storage, 1 uniform: `points` of a table
 * @binds 3 storage, 1 uniform: `points` of a table whose positions are on the device, the table's
 * two parts
 * @binds 0 storage: `points` of a function or with `candidates`, plus what their functions bind, 2
 * storage for a neighbour grid's `range` and `slot`
 * @binds 1 uniform: `shading.shade` with a shadow, the sun's light space and cascades, beside the
 * depth array and its comparison sampler
 * @binds 1 uniform: `points` with a shadow, each shadow's light, layers and views, beside their
 * depth array and its comparison sampler
 * @owns 1 or 2 buffers, a sampler, targets, a cameras.layered, passes: the sun, sky and fog; with a
 * shadow, its light space, the views of its cascades, a comparison sampler, the depth array and
 * the passes that draw it. `sunShadow` and `pointShadow` own the same for theirs
 * @records `shadow.record` with what was added to it, before the passes that shade
 * @param options.shadow the sun's shadow, with a depth pass per cascade
 * @returns lighting you destroy
 */
export function create<const O = {}>(
  root: TgpuRoot,
  options?: Checked<O, Options> & Options,
): LightingOf<O>;
export function create(root: TgpuRoot, options: Options = {}) {
  const { shading: hooks = {}, lights = [] } = options;
  const initial = { ...defaults, ...options.settings };
  const settings = root.createUniform(LightSettings, initial);
  // The CPU copy that `patch` and `write` update; the shadow follows the sun direction in it
  const sunward = new Float32Array(settings.buffer.arrayBuffer, 0, 3);
  const shadow = options.shadow && createShadow(root, options.shadow, sunward);
  const sun = initial.sunDirection;
  if (shadow && sun) shadow.aim([sun[0], sun[1], sun[2]]);

  // Preserve hooks set on the pipeline unless the options override them, and drop the shadow of a
  // lighting piped before this one
  const inject: Inject = (cfg) => {
    let lit = cfg.with(lightSettings, settings).with(moreLights, lights).with(shadowShape, null);
    if (hooks.reflect) lit = lit.with(reflect, hooks.reflect);
    if (hooks.ambient) lit = lit.with(ambient, hooks.ambient);
    if (hooks.fog) lit = lit.with(fogHook, hooks.fog);
    if (hooks.sunShadow) lit = lit.with(sunShadowHook, hooks.sunShadow);
    if (hooks.attenuation) lit = lit.with(attenuation, hooks.attenuation);
    return shadow ? shadow.inject()(lit) : lit;
  };

  const destroy = () => {
    shadow?.destroy();
  };

  return {
    settings,
    ...(shadow && { shadow }),

    inject: () => inject,

    async initAsync(compile = pipelines.compile) {
      await shadow?.initAsync(compile);
    },

    destroy,
    [Symbol.dispose]: destroy,
  };
}
