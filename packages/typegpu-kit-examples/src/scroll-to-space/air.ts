import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import {
  ALBEDO,
  CROWN,
  GROUND,
  horizonOf,
  SUN_RADIUS,
  throughAir,
  toGround,
  TOP,
} from './medium.ts';
import { createTables, RINGS, TILE } from './tables.ts';

const SEEN_SIZE = d.vec2f(128, 256);
const SEEN_STEPS = 56;
/** Heights that light is known at, packed towards the ground. */
const FLOORS = 48;
const FLOOR_POWER = 3;
const FLOOR_STEPS = 14;
/** The camera's key, and how far it follows the light: 1 would make every hour as bright. */
const KEY = 0.56;
const FOLLOW = 0.88;

/** What lights a thing at some height, per unit of sunlight above the air. */
export const Light = d.struct({
  sun: d.vec3f,
  /** The camera's exposure for an eye at this height. */
  exposure: d.f32,
  /** Light from above, from the sides and from below, as a white surface would show it. */
  up: d.vec3f,
  side: d.vec3f,
  down: d.vec3f,
});

const Between = d.struct({ kept: d.vec3f, added: d.vec3f });

const luminance = (color: d.v3f) => {
  'use gpu';
  return std.dot(color, d.vec3f(0.2126, 0.7152, 0.0722));
};

/** Angles to the zenith between which the sky from height `h` lies: its horizon and its top. */
const band = (h: number) => {
  'use gpu';
  const horizon = std.acos(horizonOf(h));
  const highest = Math.PI - std.asin(std.min(CROWN / (GROUND + h), 1));
  return d.vec2f(horizon, std.select(d.f32(0), highest, h > TOP));
};

export type Air = ReturnType<typeof createAir>;

/**
 * The air of a planet after Hillaire's 2020 tables: what gets through, what scatters many times,
 * the sky from the eye at any height from the street to orbit, and the light on things at each
 * height between.
 */
export function createAir(root: TgpuRoot) {
  const tables = createTables(root);
  const { settings, smooth, clearTo, sunAt, clearOver, manyAt, scattered } = tables;
  const seen = tables.table(SEEN_SIZE.x, SEEN_SIZE.y);
  const lights = root.createBuffer(d.arrayOf(Light, FLOORS)).$usage('storage');
  const lightsIn = lights.as('mutable');
  const lightsOut = lights.as('readonly');

  /** The sky from the eye, by azimuth from the sun, and height packed towards the horizon. */
  const bakeSeen = tgpu.computeFn({
    workgroupSize: [TILE, TILE],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const h = settings.$.eye;
    const reach = band(h);
    const u = d.f32(gid.x) / (SEEN_SIZE.x - 1);
    const half = d.f32(SEEN_SIZE.y / 2);
    let angle = d.f32(0);
    if (d.f32(gid.y) < half) {
      const c = d.f32(gid.y) / (half - 1);
      angle = reach.x - (reach.x - reach.y) * c * c * c - 1e-5;
    } else {
      const c = (d.f32(gid.y) - half) / (half - 1);
      angle = reach.x + (Math.PI - reach.x) * c * c * c + 1e-5;
    }
    const mu = std.cos(angle);
    const sunMu = settings.$.sun.y;
    const flat = std.sin(angle) * std.sqrt(std.max(1 - sunMu * sunMu, 0));
    const cosine = mu * sunMu + flat * std.cos(u * u * Math.PI);
    const light = scattered(h, mu, sunMu, cosine, SEEN_STEPS);
    std.textureStore(seen.into.$, gid.xy, d.vec4f(light, 1));
  });

  const heightOf = (floor: number) => {
    'use gpu';
    return (TOP + 10) * std.pow(floor / (FLOORS - 1), FLOOR_POWER);
  };

  /** Light on a surface from the half of the sky, or of the ground, round a direction. */
  const bakeLights = tgpu.computeFn({
    workgroupSize: [TILE],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const h = heightOf(d.f32(gid.x)) + 0.002;
    const sunMu = settings.$.sun.y;
    const sunFlat = std.sqrt(std.max(1 - sunMu * sunMu, 0));
    let up = d.vec3f();
    let side = d.vec3f();
    let down = d.vec3f();
    for (let a = 0; a < RINGS; a++) {
      for (let b = 0; b < 6; b++) {
        const mu = 1 - (2 * (d.f32(a) + 0.5)) / RINGS;
        const flat = std.sqrt(1 - mu * mu);
        const phi = (2 * Math.PI * (d.f32(b) + 0.5)) / 6;
        const cosine = mu * sunMu + flat * sunFlat * std.cos(phi);
        let light = scattered(h, mu, sunMu, cosine, FLOOR_STEPS);
        const ground = toGround(h, mu);
        if (ground > 0) {
          const sun = ((GROUND + h) * sunMu + ground * cosine) / GROUND;
          const lit = sunAt(d.f32(0), sun) * std.saturate(sun) + manyAt(d.f32(0), sun) * 3;
          light += (clearOver(h, mu, ground) * lit * ALBEDO) / Math.PI;
        }
        // Rings hold equal shares of the sphere, 2π for each half
        up += light * std.max(mu, 0);
        down += light * std.max(-mu, 0);
        side += (light * flat) / Math.PI;
      }
    }
    const share = 4 / (RINGS * 6);
    const sun = sunAt(h, sunMu);
    const felt = luminance(sun) * (0.6 / Math.PI) + luminance(up) * share;
    lightsIn.$[gid.x] = Light({
      sun,
      up: up * share,
      side: side * share,
      down: down * share,
      exposure: (KEY * std.pow(0.17, FOLLOW - 1)) / std.pow(felt + 2.5e-5, FOLLOW),
    });
  });

  const seenPipeline = root.createComputePipeline({ compute: bakeSeen });
  const lightsPipeline = root.createComputePipeline({ compute: bakeLights });

  const lightAt = (height: number) => {
    'use gpu';
    const share = std.saturate(height / (TOP + 10));
    const at = std.pow(share, 1 / FLOOR_POWER) * (FLOORS - 1);
    const low = d.u32(std.min(at, FLOORS - 2));
    const t = at - d.f32(low);
    const a = lightsOut.$[low];
    const b = lightsOut.$[low + 1];
    return Light({
      sun: std.mix(a.sun, b.sun, t),
      up: std.mix(a.up, b.up, t),
      side: std.mix(a.side, b.side, t),
      down: std.mix(a.down, b.down, t),
      exposure: std.mix(a.exposure, b.exposure, t),
    });
  };

  /** Light scattered along a direction from the eye, down to the ground or out of the air. */
  const sky = (direction: d.v3f) => {
    'use gpu';
    const h = settings.$.eye;
    const reach = band(h);
    const angle = std.acos(std.clamp(direction.y, -1, 1));
    if (angle < reach.y) {
      return d.vec3f();
    }
    const half = d.f32(SEEN_SIZE.y / 2);
    let v = d.f32(0);
    if (angle < reach.x) {
      v = std.pow((reach.x - angle) / (reach.x - reach.y), 1 / 3) * (half - 1) + 0.5;
    } else {
      v = std.pow((angle - reach.x) / (Math.PI - reach.x), 1 / 3) * (half - 1) + half + 0.5;
    }
    const flat = direction.xz / std.max(std.length(direction.xz), 1e-5);
    const sun = settings.$.sun.xz / std.max(std.length(settings.$.sun.xz), 1e-5);
    const u = std.sqrt(std.acos(std.clamp(std.dot(flat, sun), -1, 1)) / Math.PI);
    const uv = d.vec2f((u * (SEEN_SIZE.x - 1) + 0.5) / SEEN_SIZE.x, v / SEEN_SIZE.y);
    return std.textureSampleLevel(seen.from.$, smooth.$, uv, 0).xyz;
  };

  /** What `t` kilometres of air along `direction` let through and add. */
  const between = (direction: d.v3f, t: number) => {
    'use gpu';
    const h = settings.$.eye;
    const mu = direction.y;
    const kept = clearOver(h, mu, t);
    const ground = toGround(h, mu);
    const all = clearOver(h, mu, std.select(throughAir(h, mu).y, ground, ground > 0));
    const share = std.saturate((1 - kept) / std.max(1 - all, d.vec3f(1e-4)));
    return Between({ kept, added: sky(direction) * share });
  };

  return {
    sky,
    /** What lights a thing `height` kilometres up. */
    lightAt,
    /** A unit vector towards the sun. */
    sun: () => {
      'use gpu';
      return d.vec3f(settings.$.sun);
    },
    /** The eye's height in kilometres. */
    eye: () => {
      'use gpu';
      return settings.$.eye;
    },
    /** The camera's exposure where the eye is. */
    exposure: () => {
      'use gpu';
      return lightAt(settings.$.eye).exposure;
    },
    between,
    /** `color` seen through `t` kilometres of air along `direction`. */
    through: (color: d.v3f, direction: d.v3f, t: number) => {
      'use gpu';
      const air = between(direction, t);
      return color * air.kept + air.added;
    },
    /** The sun's disc with its darker rim, through the air. */
    disc: (direction: d.v3f) => {
      'use gpu';
      const away = std.length(direction - settings.$.sun) / (SUN_RADIUS * 1.7);
      const h = settings.$.eye;
      const rim = std.sqrt(std.max(1 - away * away, 0));
      const shown = std.step(horizonOf(h), direction.y) * std.smoothstep(1, 0.9, away);
      return clearTo(h, direction.y) * (shown * (0.4 + 0.6 * rim) * 16);
    },
    /** What the sun's light does in a lens: a tight bloom and six thin rays. */
    glare: (direction: d.v3f) => {
      'use gpu';
      const sun = settings.$.sun;
      const across = std.normalize(std.cross(sun, d.vec3f(0, 1, 0)));
      const p = d.vec2f(std.dot(direction, across), std.dot(direction, std.cross(across, sun)));
      const away = std.length(p);
      const rays = std.pow(std.abs(std.cos(std.atan2(p.y, p.x) * 3 + 0.4)), 60);
      const light =
        0.5 * std.exp(-away * 55) + rays * std.exp(-away * 24) * 0.26 + 0.014 * std.exp(-away * 9);
      return sunAt(settings.$.eye, sun.y) * (light * std.step(0, std.dot(direction, sun)));
    },
    place(sun: d.v3f, haze: number) {
      settings.patch({ sun, haze });
    },
    /** Moves the eye, in kilometres above the ground. */
    raise(eye: number) {
      settings.patch({ eye });
    },
    /** Records what depends on the haze alone. */
    bake: tables.bake,
    /** Records the light at every height, which depends on the sun too. */
    light(pass: TgpuComputePass) {
      lightsPipeline.with(pass).dispatchWorkgroups(FLOORS / TILE);
    },
    /** Records what depends on the eye too. */
    look(pass: TgpuComputePass) {
      seenPipeline.with(pass).dispatchWorkgroups(SEEN_SIZE.x / TILE, SEEN_SIZE.y / TILE);
    },
  };
}
