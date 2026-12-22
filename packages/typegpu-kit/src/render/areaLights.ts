/**
 * Lights surfaces from glowing rectangles, such as screens, windows, ceiling panels and softboxes.
 * A smooth surface reflects each light as a sharp rectangle, and a rougher one blurs it. The lights
 * are rows of a table you own.
 *
 * @module
 */

import type { Checked, Inject } from '../inject.ts';
import type { Compile } from '../pipelines.ts';
import { define, type Rows, type Table } from '../table.ts';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { createAreaShadow, type AreaShadow, type AreaShadowOptions } from './areaShadow.ts';
import { REFLECTANCE, TRANSFORM } from './ltcTables.ts';
import type { Material, Point } from './shading.ts';
import { areasReflected } from './shared.ts';

export type {
  AreaShadow,
  AreaShadowOptions,
  AreaShadowPrepareOptions,
  AreaShadowRecordOptions,
} from './areaShadow.ts';

// The panel's front needs no field: it faces `cross(right, up)`
const areaLightFields = {
  /** Sets the centre of the rectangle in world space. */
  position: d.vec3f,
  /**
   * Sets the distance in world units from the nearest point of the rectangle where its light
   * reaches zero.
   */
  range: d.f32,
  /**
   * Reaches from the centre to the middle of the right edge, as seen from the lit side, so its
   * length is half the width.
   */
  right: d.vec3f,
  /** Lights both sides when it is 1, and only the side facing `cross(right, up)` when it is 0. */
  twoSided: d.u32,
  /**
   * Reaches from the centre to the middle of the top edge, at a right angle to `right`, so its
   * length is half the height.
   */
  up: d.vec3f,
  /**
   * Multiplies `color`. A white matte surface close to a large light of intensity 1 has a
   * brightness of about 1, whatever the light's size.
   */
  intensity: d.f32,
  /** Sets the light colour in linear colour space. */
  color: d.vec3f,
};

/** This table holds rectangular area lights, whose fields the CPU writes. */
export const AreaLight = /* @__PURE__ */ define('AreaLight', { host: areaLightFields });

/**
 * Holds a white square one unit across that faces +Z, with intensity 1 and range 10, for the
 * `defaults` of a table of area lights, since table fields start at zero:
 * `table.create(root, areaLights.AreaLight, { capacity, defaults: areaLights.WHITE })`.
 */
export const WHITE: {
  readonly range: number;
  readonly right: d.v3f;
  readonly up: d.v3f;
  readonly intensity: number;
  readonly color: d.v3f;
} = Object.freeze({
  range: 10,
  right: d.vec3f(0.5, 0, 0),
  up: d.vec3f(0, 0.5, 0),
  intensity: 1,
  color: d.vec3f(1),
});

/** This schema holds the `right` and `up` of a light, as `facing` returns them. */
export const Sides = /* @__PURE__ */ d.struct({ right: d.vec3f, up: d.vec3f });
export type Sides = d.InferGPU<typeof Sides>;

/**
 * Returns the `right` and `up` of a light `width` by `height` world units across that shines along
 * `direction`, of any length, with its top edge towards +Y, or towards -Z when it shines straight
 * up or down. Spread it into a row: `lights.add({ position, ...areaLights.facing(d.vec3f(0, -1, 0),
 * 2, 1) })`. It runs on the CPU and in shaders.
 */
export const facing = (direction: d.v3f, width: number, height: number) => {
  'use gpu';
  const front = std.normalize(direction);
  const level = std.abs(front.y) < 0.9999;
  const top = std.select(d.vec3f(0, 0, -1), d.vec3f(0, 1, 0), level);
  const right = std.normalize(std.cross(top, front));
  return Sides({ right: right * (width / 2), up: std.cross(front, right) * (height / 2) });
};

export interface Options {
  /**
   * Adds the reflections of the lights. When false, every surface reflects their light in its own
   * colour as `shading.lambert` does, and the module allocates nothing. Default true.
   */
  readonly specular?: boolean;
  /**
   * Gives up to four lights a shadow each, which `areas.shadow.cast` assigns. Needs the depth and
   * normals of the scene before it is shaded, and a table whose rows the CPU holds, not a
   * `table.view`. Default none.
   */
  readonly shadow?: AreaShadowOptions;
}

export interface AreaLights extends Disposable {
  /**
   * Returns the light a surface reflects from these lights, for a shader that doesn't call
   * `shading.shade` or `shading.direct`. It carries its own fills, but with `shadow` it also reads
   * what `areas.shadow` shares.
   * @gpu
   */
  readonly reflected: (material: Material, point: Point) => d.v3f;
  /**
   * Adds these lights to `shading.shade` and `shading.direct` in pipelines created from the
   * configuration it is piped into, beside the lighting's own `inject()`.
   */
  inject(): Inject;
  /** Provides the lights' shadows when enabled in the options. */
  readonly shadow?: AreaShadow;
  /** Compiles the pipelines of the shadows. Resolves at once without them. */
  initAsync(compile?: Compile): Promise<void>;
  /** Destroys the module's textures and shadows. The table stays yours. */
  destroy(): void;
}

/** These area lights include `shadow` when the options enable it. */
export type AreaLightsOf<O> = AreaLights &
  (O extends { shadow: object } ? { readonly shadow: AreaShadow } : {});

/** Texels along each side of the tables. */
const SIDE = 64;
/** The lowest roughness the tables are read at, where `shading.pbr` stops sharpening too. */
const SMOOTHEST = Math.sqrt(0.002);

/**
 * Integrates one edge of a polygon on the unit sphere around the point, over 2π. Adapted from
 * `IntegrateEdgeVec` in selfshadow/ltc_code, under the licence in `ltcTables.ts`.
 */
const edge = (from: d.v3f, to: d.v3f) => {
  'use gpu';
  const cosine = std.dot(from, to);
  const x = std.abs(cosine);
  const fit = (0.8543985 + (0.4965155 + 0.0145206 * x) * x) / (3.417594 + (4.1616724 + x) * x);
  const axis = std.cross(from, to);
  // Read the sine from the cross product: 1 - cosine² rounds to 0 for a side near half a turn, as
  // the clipped side of a panel close to the surface is
  const obtuse = 0.5 / std.max(std.length(axis), 1e-7) - fit;
  return axis * std.select(obtuse, fit, cosine > 0);
};

/**
 * A convex shape's edges, summed over the horizon of +Z. The shape crosses the horizon at most once
 * each way, and runs along it between the two.
 */
const Outline = d.struct({ sum: d.vec3f, sets: d.vec3f, rises: d.vec3f });

/**
 * Adds a side between two unit vectors, clipped exactly at the horizon as `ClipQuadToHorizon` in
 * selfshadow/ltc_code does.
 */
const addSide = (outline: d.ref<d.Infer<typeof Outline>>, from: d.v3f, to: d.v3f) => {
  'use gpu';
  if (from.z > 0 && to.z > 0) {
    outline.$.sum += edge(from, to);
  } else if (from.z > 0) {
    outline.$.sets = std.normalize(to * from.z - from * to.z);
    outline.$.sum += edge(from, outline.$.sets);
  } else if (to.z > 0) {
    outline.$.rises = std.normalize(from * to.z - to * from.z);
    outline.$.sum += edge(outline.$.rises, to);
  }
};

/** The GGX lobe around one point, in the surface's frame: X along the view, Z along the normal. */
const Lobe = d.struct({
  /** The four entries of the matrix that turns the lobe into a clamped cosine around +Z. */
  fit: d.vec4f,
  view: d.vec3f,
  /** The share of the lobe over the surface's horizon. */
  over: d.f32,
  /** The light a white mirror of this roughness reflects from all around. */
  reflectance: d.f32,
  /** The mean over the lobe of Schlick's weight, which takes the reflectance from f0 to 1. */
  glancing: d.f32,
});

const toCosine = (lobe: d.Infer<typeof Lobe>, v: d.v3f) => {
  'use gpu';
  const m = lobe.fit;
  return d.vec3f(m.x * v.x + m.z * v.z, v.y, m.y * v.x + m.w * v.z);
};

/** Turns a direction back from `toCosine`, without its length. */
const fromCosine = (lobe: d.Infer<typeof Lobe>, v: d.v3f) => {
  'use gpu';
  const m = lobe.fit;
  return d.vec3f(m.w * v.x - m.z * v.z, (m.x * m.w - m.y * m.z) * v.y, m.x * v.z - m.y * v.x);
};

/**
 * Returns the mean of Schlick's weight over the part of the lobe that a rectangle fills, from the
 * rectangle's middle where it is small to the whole lobe's mean where it fills the lobe.
 */
const glancing = (lobe: d.Infer<typeof Lobe>, seen: d.v3f) => {
  'use gpu';
  const middle = fromCosine(lobe, seen);
  const apart = std.dot(lobe.view, middle) / std.max(std.length(middle), 1e-10);
  const missed = 1 - std.sqrt(std.saturate(0.5 + 0.5 * apart));
  const squared = missed * missed;
  return std.mix(squared * squared * missed, lobe.glancing, std.saturate(seen.z / lobe.over));
};

/**
 * Integrates a rectangle over the horizon of +Z, from its corners in order around it, relative to
 * the point. The result points at the middle of what shows, and its Z is the share of the
 * cosine-weighted hemisphere that shows. Its sign follows the corners' order.
 */
const covered = (a: d.v3f, b: d.v3f, c: d.v3f, e: d.v3f) => {
  'use gpu';
  const corners = [std.normalize(a), std.normalize(b), std.normalize(c), std.normalize(e)];
  const outline = d.ref(Outline());
  for (const i of tgpu.unroll([0, 1, 2, 3])) addSide(outline, corners[i], corners[(i + 1) % 4]);
  return outline.$.sum + edge(outline.$.sets, outline.$.rises);
};

/**
 * Moves a rectangle to where the lobe is a clamped cosine around +Z, and integrates what shows over
 * both the surface's horizon and the lobe's, which differ where the lobe leans. A rectangle wholly
 * under the surface gives exactly 0.
 */
const mirroredShare = (lobe: d.Infer<typeof Lobe>, a: d.v3f, b: d.v3f, c: d.v3f, e: d.v3f) => {
  'use gpu';
  if (std.min(std.min(a.z, b.z), std.min(c.z, e.z)) >= 0) {
    return covered(toCosine(lobe, a), toCosine(lobe, b), toCosine(lobe, c), toCosine(lobe, e));
  }

  // Clipping to the surface first leaves up to five sides, the last along its horizon
  const corners = [d.vec3f(a), d.vec3f(b), d.vec3f(c), d.vec3f(e)];
  const outline = d.ref(Outline());
  let crossed = false;
  let left = d.vec3f();
  let entered = d.vec3f();
  for (const i of tgpu.unroll([0, 1, 2, 3, 4])) {
    let start = d.vec3f(left);
    let end = d.vec3f(entered);
    let shows = crossed;
    if (i < 4) {
      start = d.vec3f(corners[i % 4]);
      end = d.vec3f(corners[(i + 1) % 4]);
      const from = start.z;
      const to = end.z;
      shows = from > 0 || to > 0;
      if (from > 0 && to <= 0) {
        end = end * from - start * to;
        left = d.vec3f(end);
        crossed = true;
      } else if (from <= 0 && to > 0) {
        start = start * to - end * from;
        entered = d.vec3f(start);
        crossed = true;
      }
    }
    if (shows) {
      const from = std.normalize(toCosine(lobe, start));
      addSide(outline, from, std.normalize(toCosine(lobe, end)));
    }
  }
  return outline.$.sum + edge(outline.$.sets, outline.$.rises);
};

/** Returns the matrix into the surface's frame: X along the view, Z along the normal. */
const frameOf = (point: Point) => {
  'use gpu';
  const normal = point.normal;
  const aside = point.view - normal * std.dot(normal, point.view);
  const length = std.length(aside);
  // Any tangent does where the view runs along the normal
  const off = std.select(d.vec3f(0, 0, 1), d.vec3f(0, 1, 0), std.abs(normal.z) > 0.9);
  let tangent = std.normalize(std.cross(off, normal));
  if (length > 1e-3) tangent = aside / length;
  return std.transpose(d.mat3x3f(tangent, std.cross(normal, tangent), normal));
};

/**
 * Returns the tables' texture coordinates for a roughness and the cosine between the normal and
 * the view, whose ends fall on the centres of the outermost texels.
 */
const texelOf = (roughness: number, cosine: number) => {
  'use gpu';
  const place = d.vec2f(std.clamp(roughness, SMOOTHEST, 1), std.sqrt(1 - cosine));
  return (place * (SIDE - 1) + 0.5) / SIDE;
};

/** Uploads one table. Bytes avoid `Float16Array`, which Hermes lacks. */
function tableOf<F extends 'rgba16float' | 'rg16float'>(root: TgpuRoot, format: F, base64: string) {
  const text = atob(base64);
  const bytes = new Uint8Array(text.length);
  for (let i = 0; i < text.length; i++) bytes[i] = text.charCodeAt(i);
  const texture = root.createTexture({ size: [SIDE, SIDE], format }).$usage('sampled');
  texture.write(bytes);
  return texture;
}

/** Creates the tables of GGX fits, which a point reads once for all its lights. */
function createLobes(root: TgpuRoot) {
  const transform = tableOf(root, 'rgba16float', TRANSFORM).$name('ltcTransform');
  const reflectance = tableOf(root, 'rg16float', REFLECTANCE).$name('ltcReflectance');
  const transforms = transform.createView(d.texture2d(d.f32));
  const reflectances = reflectance.createView(d.texture2d(d.f32));
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  return {
    /** Reads the tables once for a point, whatever the number of its lights. */
    at: (view: d.v3f, roughness: number) => {
      'use gpu';
      const texel = texelOf(roughness, std.saturate(view.z));
      const fit = std.textureSampleLevel(transforms.$, smooth.$, texel, 0);
      const ends = std.textureSampleLevel(reflectances.$, smooth.$, texel, 0);
      return Lobe({
        fit,
        view,
        over: 0.5 + 0.5 * fit.x * std.inverseSqrt(fit.x * fit.x + fit.y * fit.y),
        reflectance: ends.x,
        glancing: ends.y / ends.x,
      });
    },

    destroy() {
      transform.destroy();
      reflectance.destroy();
    },
  };
}

type Lobes = ReturnType<typeof createLobes>;

interface Shares {
  /** Returns the shares of every shadowed light that reach a point. */
  readonly shares: (position: d.v3f, normal: d.v3f) => d.v4f;
  /** Picks the share of one light. */
  readonly shareOf: (shares: d.v4f, slot: number) => number;
}

const areaLoop = (
  lights: Rows<typeof AreaLight>['gpu'],
  lobes: Lobes | undefined,
  shadows: Shares | undefined,
) => {
  const areaLightSum = (material: Material, point: Point) => {
    'use gpu';
    const frame = frameOf(point);
    let lobe = Lobe();
    let f0 = d.vec3f();
    if (lobes !== undefined) {
      lobe = lobes.at(frame * point.view, material.roughness);
      f0 = std.mix(d.vec3f(0.04), material.color, material.metallic);
    }

    let shares = d.vec4f();
    if (shadows !== undefined) shares = shadows.shares(point.position, point.normal);
    let matte = d.vec3f();
    let mirrored = d.vec3f();
    for (let slot = d.u32(0); slot < lights.span(); slot++) {
      const center = lights.position(slot) - point.position;
      const range = lights.range(slot);
      const right = lights.right(slot);
      const up = lights.up(slot);

      // Measure the range from the nearest point, so a long strip lights evenly along its length
      const across = std.dot(center, right) / std.max(std.dot(right, right), 1e-12);
      const along = std.dot(center, up) / std.max(std.dot(up, up), 1e-12);
      const nearest = center - right * std.clamp(across, -1, 1) - up * std.clamp(along, -1, 1);
      const squared = std.dot(nearest, nearest);
      // Empty slots retain light data, so a passing range test must also check the live bit
      if (squared >= range * range || !lights.alive(slot)) continue;

      const behind = std.dot(std.cross(right, up), center);
      if (behind >= 0 && lights.twoSided(slot) === 0) continue;

      const ratio = squared / (range * range);
      const fade = std.saturate(1 - ratio * ratio);
      let radiance = lights.color(slot) * (lights.intensity(slot) * fade * fade);
      if (shadows !== undefined) radiance = radiance * shadows.shareOf(shares, slot);
      // The edges run the other way round seen from behind
      const winding = std.sign(behind);

      const middle = frame * center;
      const x = frame * right;
      const y = frame * up;
      const a = middle - x - y;
      const b = middle + x - y;
      const c = middle + x + y;
      const e = middle - x + y;

      matte += radiance * std.max(covered(a, b, c, e).z * winding, 0);
      if (lobes !== undefined) {
        const seen = mirroredShare(lobe, a, b, c, e) * winding;
        const fresnel = f0 + (1 - f0) * glancing(lobe, seen);
        mirrored += radiance * fresnel * std.max(seen.z, 0);
      }
    }

    if (lobes === undefined) return material.color * matte;
    return material.color * (1 - material.metallic) * matte + mirrored * lobe.reflectance;
  };
  return areaLightSum;
};

/**
 * Creates area lights from the rows of a table of `areaLights.AreaLight`, which you flush and
 * destroy. Pipe `inject()` into each pipeline beside the lighting's, and `shading.shade` adds
 * them to the sun and point lights.
 *
 * Reflections follow GGX and diffuse light follows Lambert, by linearly transformed cosines. The
 * lighting's `reflect` and `attenuation` hooks don't apply, because each takes light from one
 * direction and this integrates the whole rectangle. The lights don't reach `shading.incoming`, and
 * stay invisible themselves, so draw a glowing surface where each one is.
 *
 * With `shadow`, the lights that `shadow.cast` picks darken what they can't see. Each pixel of the
 * depth sends a ray to each panel through a depth map, or a few beside a soft edge, and two passes
 * smooth what the rays find over neighbouring pixels and over frames. A shadow dims a light's whole
 * reflection at a point, so a mirror shows no outline of the caster within it. Share `areas.shadow`
 * with the passes that shade. A point they show that the depth doesn't, such as one behind glass,
 * takes the shadow of the nearest surface like it.
 *
 * @injects hook the area lights that `shading.shade` and `shading.direct` add
 * @binds 2 storage, 1 uniform: the table's rows, live bits and span, beside two textures and a
 * sampler
 * @binds 0 storage, 2 uniform: with `shadow`, each shadow's place and the size of the depth, plus the
 * shadow's camera when the pass has another, beside three shared textures
 * @allocates on resize: five textures for a new depth size and the bind groups of their passes; so
 * does a new depth or normal texture
 * @owns 0 to 2 textures, 0 to 3 samplers, 0 to 2 buffers, targets, a cameras.layered, passes, 0 to 3
 * pipelines, bind groups: the fits of GGX, 48 KB, or nothing without `specular`; with `shadow`, its
 * places, the frame's state, the views of its layers, the depth array, 17 MB a shadow or 34 MB with
 * `twoSided` at the default size, the passes that draw it and the three that trace and smooth
 * @records `shadow.record` with what was added to it, after the pass that draws `depth` and
 * `normal`, before the passes that shade: a depth pass per layer and three full-screen passes
 * @param options.shadow shadows that `cast` gives to lights of the table, with four maps for each
 * side of a panel that lights
 * @param lights the area lights, as a table or a `table.view` of `areaLights.AreaLight`. Every lit
 * point visits each slot up to the highest live one
 * @returns area lights you destroy
 */
export function create<const O = {}>(
  root: TgpuRoot,
  lights: O extends { shadow: object } ? Table<typeof AreaLight> : Rows<typeof AreaLight>,
  options?: Checked<O, Options> & Options,
): AreaLightsOf<O>;
export function create(
  root: TgpuRoot,
  lights: Rows<typeof AreaLight>,
  options: Options = {},
): AreaLights {
  const { specular = true } = options;
  if (options.shadow && !('fields' in lights)) {
    throw new Error(
      'To use `shadow`, give `areaLights.create` a table from `table.create`. The CPU places the shadows from its rows, which a `table.view` lacks.',
    );
  }
  const shadows =
    options.shadow && createAreaShadow(root, options.shadow, lights as Table<typeof AreaLight>);
  const lobes = specular ? createLobes(root) : undefined;
  const reflected = areaLoop(lights.gpu, lobes, shadows);
  const inject: Inject = (cfg) => cfg.with(areasReflected, reflected);
  const destroy = () => {
    lobes?.destroy();
    shadows?.handle.destroy();
  };

  return {
    reflected,
    ...(shadows && { shadow: shadows.handle }),
    inject: () => inject,
    async initAsync(compile) {
      await shadows?.handle.initAsync(compile);
    },
    destroy,
    [Symbol.dispose]: destroy,
  };
}
