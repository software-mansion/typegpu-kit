import type { Frame } from '@typegpu/kit';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { Air, PLANETS, type AirValues } from './planets.ts';

const TAU = Math.PI * 2;
/** Texels of the three tables. */
const THROUGH = d.vec2u(256, 64);
const BOUNCED = d.vec2u(32, 32);
const SKY = d.vec2u(256, 128);
/** Steps along a ray in each, and the directions a texel of the bounced light gathers. */
const THROUGH_STEPS = 40;
const BOUNCED_STEPS = 20;
const BOUNCED_ROWS = 8;
const SKY_STEPS = 30;
/** Directions round and up the sky that the lamp's light is summed over. */
const SUM = d.vec2u(48, 20);
/** How tightly the light of a sun's glow is gathered round it. */
const GLOW = 36;
/** A bulb's own touch: how far its colours stand from grey, 1 as summed. */
const VIVID = 1.6;
/** The room light the camera settles on, and how much of a change it takes out. */
const KEY = 0.42;
const ADAPTED = 0.82;
/** The mean light of the sky in the globe that the camera would settle on for it alone. */
const SEEN = 0.2;

/** The suns the sky is lit by: their directions and light. */
export const Suns = d.struct({
  first: d.vec3f,
  firstLight: d.vec3f,
  second: d.vec3f,
  secondLight: d.vec3f,
  /** Seconds the camera adapts over this frame; negative adapts at once. */
  dt: d.f32,
});

/** What the globe gives the room, integrated from its sky, and the camera's exposure. */
export const Lamp = d.struct({
  /** Light from round each sun: its disc through the air and the glow that the dust makes. */
  first: d.vec3f,
  second: d.vec3f,
  /** The mean of the whole sky. */
  sky: d.vec3f,
  /** Each sun alone, through the air, for the landscape in the globe. */
  firstDisc: d.vec3f,
  secondDisc: d.vec3f,
  exposure: d.f32,
  /** The exposure for looking into the globe, where the sky counts for more than its sun. */
  seen: d.f32,
});

/** Share of light scattered into a direction by dust, for each colour's asymmetry. */
const dustPhase = (cosine: number, g: d.v3f) => {
  'use gpu';
  const g2 = g * g;
  const base = 1 + g2 - g * (2 * cosine);
  return (1 - g2) / (std.pow(std.max(base, d.vec3f(1e-4)), d.vec3f(1.5)) * (2 * TAU));
};

const gasPhase = (cosine: number) => {
  'use gpu';
  return (3 / (8 * TAU)) * (1 + cosine * cosine);
};

/** Distance to a sphere of `radius` from inside it, at `r` from its centre along cosine `mu`. */
const toShell = (r: number, mu: number, radius: number) => {
  'use gpu';
  const inside = r * r * (mu * mu - 1) + radius * radius;
  return std.max(-r * mu + std.sqrt(std.max(inside, 0)), 0);
};

/** Distance to the ground, or -1 for a ray that misses it. */
const toGround = (r: number, mu: number, radius: number) => {
  'use gpu';
  const inside = r * r * (mu * mu - 1) + radius * radius;
  if (inside < 0 || mu >= 0) return d.f32(-1);
  return std.max(-r * mu - std.sqrt(inside), 0);
};

export const luminance = (light: d.v3f) => {
  'use gpu';
  return std.dot(light, d.vec3f(0.2126, 0.7152, 0.0722));
};

const vivid = (light: d.v3f) => {
  'use gpu';
  return std.max(std.mix(d.vec3f(luminance(light)), light, VIVID), d.vec3f());
};

/**
 * An atmosphere in physical units, in tables a compute pass bakes, after Hillaire 2020, "A Scalable
 * and Production Ready Sky and Atmosphere Rendering Technique": how much light passes through the
 * air, what it scatters more than once, and the sky all round one eye. The first two follow a
 * planet, the sky its suns. The lamp's light is then summed from the sky on the GPU.
 */
export function createAir(root: TgpuRoot) {
  const table = (size: d.v2u) =>
    root
      .createTexture({ size: [size.x, size.y], format: 'rgba16float' })
      .$usage('storage', 'sampled');
  const store = d.textureStorage2d('rgba16float', 'write-only');
  const throughTable = table(THROUGH);
  const bouncedTable = table(BOUNCED);
  const skyTable = table(SKY);
  const through = throughTable.createView();
  const bounced = bouncedTable.createView();
  const sky = skyTable.createView();
  const throughOut = throughTable.createView(store);
  const bouncedOut = bouncedTable.createView(store);
  const skyOut = skyTable.createView(store);
  const clamped = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const wrapped = root.createSampler({
    magFilter: 'linear',
    minFilter: 'linear',
    addressModeU: 'repeat',
  });

  const air = root.createUniform(Air, PLANETS[0]!.air);
  const suns = root.createUniform(Suns);
  const lamp = root.createMutable(Lamp);

  /** Density of the gas, the dust and the layer at an altitude. */
  const densities = (altitude: number) => {
    'use gpu';
    const h = std.max(altitude, 0);
    return d.vec3f(
      std.exp(-h / air.$.gasHeight),
      std.exp(-h / air.$.dustHeight),
      std.max(1 - std.abs(h - air.$.layerMiddle) / air.$.layerWidth, 0),
    );
  };

  /** Light lost per kilometre. */
  const lossOf = (density: d.v3f) => {
    'use gpu';
    return (
      air.$.gas * density.x + (air.$.dust + air.$.dustLoss) * density.y + air.$.layer * density.z
    );
  };

  const bakeThrough = tgpu.computeFn({
    workgroupSize: [8, 8],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= THROUGH.x || gid.y >= THROUGH.y) return;
    const uv = d.vec2f(gid.xy) / (d.vec2f(THROUGH) - 1);
    const ground = air.$.ground;
    const reach = std.sqrt((air.$.top - ground) * (air.$.top + ground));
    const rho = reach * uv.y;
    const r = std.sqrt(rho * rho + ground * ground);
    const nearest = air.$.top - r;
    const far = nearest + uv.x * (rho + reach - nearest);
    let mu = d.f32(1);
    if (far > 1e-4) {
      mu = std.clamp((reach * reach - rho * rho - far * far) / (2 * r * far), -1, 1);
    }
    let depth = d.vec3f();
    const step = far / THROUGH_STEPS;
    for (let i = d.u32(0); i < THROUGH_STEPS; i++) {
      const t = (d.f32(i) + 0.5) * step;
      const height = std.sqrt(r * r + t * t + 2 * r * mu * t) - ground;
      depth += lossOf(densities(height)) * step;
    }
    std.textureStore(throughOut.$, gid.xy, d.vec4f(std.exp(depth * -1), 1));
  });

  /** Light left from beyond the air at `r` from the centre, along cosine `mu`, over the horizon. */
  const lightThrough = (r: number, mu: number) => {
    'use gpu';
    const ground = air.$.ground;
    const reach = std.sqrt((air.$.top - ground) * (air.$.top + ground));
    const rho = std.sqrt(std.max((r - ground) * (r + ground), 0));
    const far = toShell(r, mu, air.$.top);
    const nearest = air.$.top - r;
    const u = std.saturate((far - nearest) / (rho + reach - nearest));
    const uv =
      (d.vec2f(u, std.saturate(rho / reach)) * (d.vec2f(THROUGH) - 1) + 0.5) / d.vec2f(THROUGH);
    // The ground hides the sun, softly over its disc
    const horizon = -rho / r;
    const shown = std.smoothstep(-0.012, 0.012, mu - horizon);
    return std.textureSampleLevel(through.$, clamped.$, uv, 0).xyz * shown;
  };

  const bouncedAt = (altitude: number, mu: number) => {
    'use gpu';
    const at = d.vec2f(mu * 0.5 + 0.5, altitude / (air.$.top - air.$.ground));
    const uv = (std.saturate(at) * (d.vec2f(BOUNCED) - 1) + 0.5) / d.vec2f(BOUNCED);
    return std.textureSampleLevel(bounced.$, clamped.$, uv, 0).xyz;
  };

  const bakeBounced = tgpu.computeFn({
    workgroupSize: [8, 8],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= BOUNCED.x || gid.y >= BOUNCED.y) return;
    const uv = d.vec2f(gid.xy) / (d.vec2f(BOUNCED) - 1);
    const sunUp = uv.x * 2 - 1;
    const sun = d.vec3f(std.sqrt(std.max(1 - sunUp * sunUp, 0)), sunUp, 0);
    const start = air.$.ground + std.clamp(uv.y, 0.002, 0.998) * (air.$.top - air.$.ground);
    let gathered = d.vec3f();
    let again = d.vec3f();
    for (let i = d.u32(0); i < BOUNCED_ROWS * BOUNCED_ROWS; i++) {
      const up = 1 - (2 * (d.f32(i % BOUNCED_ROWS) + 0.5)) / BOUNCED_ROWS;
      const turn = (TAU * (std.floor(d.f32(i) / BOUNCED_ROWS) + 0.5)) / BOUNCED_ROWS;
      const across = std.sqrt(1 - up * up);
      const ray = d.vec3f(std.cos(turn) * across, up, std.sin(turn) * across);
      const hit = toGround(start, up, air.$.ground);
      const far = std.select(hit, toShell(start, up, air.$.top), hit < 0);
      const step = far / BOUNCED_STEPS;
      let left = d.vec3f(1);
      for (let k = d.u32(0); k < BOUNCED_STEPS; k++) {
        const at = d.vec3f(0, start, 0) + ray * ((d.f32(k) + 0.5) * step);
        const r = std.length(at);
        const density = densities(r - air.$.ground);
        const loss = std.max(lossOf(density), d.vec3f(1e-9));
        const scattered = air.$.gas * density.x + air.$.dust * density.y;
        const passed = std.exp(loss * -step);
        const part = (left - left * passed) / loss;
        gathered += part * scattered * lightThrough(r, std.dot(at, sun) / r) * (1 / (2 * TAU));
        again += part * scattered;
        left *= passed;
      }
      if (hit >= 0) {
        const at = d.vec3f(0, start, 0) + ray * far;
        const facing = std.dot(at, sun) / std.length(at);
        gathered +=
          left *
          lightThrough(air.$.ground, facing) *
          air.$.albedo *
          (std.saturate(facing) * (2 / TAU));
      }
    }
    const share = 1 / (BOUNCED_ROWS * BOUNCED_ROWS);
    // Every further bounce repeats the last, so they sum as a geometric series
    const all = (gathered * share) / (1 - std.min(again * share, d.vec3f(0.96)));
    std.textureStore(bouncedOut.$, gid.xy, d.vec4f(all, 1));
  });

  /** Light scattered towards the eye at a point by one sun. */
  const scatteredFrom = (at: d.v3f, density: d.v3f, ray: d.v3f, sun: d.v3f) => {
    'use gpu';
    const r = std.length(at);
    const mu = std.dot(at, sun) / r;
    const cosine = std.dot(ray, sun);
    const gas = air.$.gas * density.x;
    const dust = air.$.dust * density.y;
    const once =
      lightThrough(r, mu) * (gas * gasPhase(cosine) + dust * dustPhase(cosine, air.$.forward));
    return once + (gas + dust) * bouncedAt(r - air.$.ground, mu);
  };

  /** Texels gather at the horizon, where the sky changes fastest. */
  const bakeSky = tgpu.computeFn({
    workgroupSize: [8, 8],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= SKY.x || gid.y >= SKY.y) return;
    const uv = (d.vec2f(gid.xy) + 0.5) / d.vec2f(SKY);
    const turn = uv.x * TAU;
    const v = uv.y * 2 - 1;
    const rise = std.sign(v) * v * v * (TAU / 4);
    const across = std.cos(rise);
    const ray = d.vec3f(std.sin(turn) * across, std.sin(rise), -std.cos(turn) * across);
    const start = air.$.ground + air.$.eye;
    const hit = toGround(start, ray.y, air.$.ground);
    const far = std.select(hit, toShell(start, ray.y, air.$.top), hit < 0);
    let left = d.vec3f(1);
    let light = d.vec3f();
    let before = d.f32(0);
    for (let i = d.u32(0); i < SKY_STEPS; i++) {
      const share = (d.f32(i) + 1) / SKY_STEPS;
      const t = far * share * share;
      const step = t - before;
      const at = d.vec3f(0, start, 0) + ray * (before + step * 0.4);
      before = t;
      const density = densities(std.length(at) - air.$.ground);
      const loss = std.max(lossOf(density), d.vec3f(1e-9));
      const passed = std.exp(loss * -step);
      let source = scatteredFrom(at, density, ray, suns.$.first) * suns.$.firstLight;
      if (suns.$.secondLight.x > 0) {
        source += scatteredFrom(at, density, ray, suns.$.second) * suns.$.secondLight;
      }
      light += (left * (source - source * passed)) / loss;
      left *= passed;
    }
    std.textureStore(skyOut.$, gid.xy, d.vec4f(light, 1));
  });

  /** The sky in a direction, with the eye's sun at -Z. */
  const skyAt = (ray: d.v3f) => {
    'use gpu';
    const rise = std.asin(std.clamp(ray.y, -1, 1));
    const v = std.sign(rise) * std.sqrt(std.abs(rise) / (TAU / 4));
    const u = std.atan2(ray.x, -ray.z) / TAU;
    return std.textureSampleLevel(sky.$, wrapped.$, d.vec2f(u, v * 0.5 + 0.5), 0).xyz;
  };

  const sumLamp = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    let first = d.vec4f();
    let second = d.vec4f();
    let mean = d.vec4f();
    for (let y = d.u32(0); y < SUM.y; y++) {
      const rise = ((d.f32(y) + 0.5) / SUM.y) * (TAU / 4);
      const across = std.cos(rise);
      for (let x = d.u32(0); x < SUM.x; x++) {
        const turn = ((d.f32(x) + 0.5) / SUM.x) * TAU;
        const ray = d.vec3f(std.sin(turn) * across, std.sin(rise), -std.cos(turn) * across);
        const light = d.vec4f(skyAt(ray), 1) * across;
        mean += light;
        first += light * std.pow(std.max(std.dot(ray, suns.$.first), 0), GLOW);
        second += light * std.pow(std.max(std.dot(ray, suns.$.second), 0), GLOW);
      }
    }
    const r = air.$.ground + air.$.eye;
    const firstDisc = lightThrough(r, suns.$.first.y) * suns.$.firstLight;
    const secondDisc = lightThrough(r, suns.$.second.y) * suns.$.secondLight;
    const whole = mean.xyz / mean.w;
    const lit = first.xyz / std.max(first.w, 1e-4) + firstDisc * 0.06;
    const lit2 =
      (second.xyz / std.max(second.w, 1e-4)) * std.saturate(luminance(suns.$.secondLight)) +
      secondDisc * 0.06;
    const level = std.max(luminance(lit + lit2 + whole), 1e-5);
    const goal = KEY / std.pow(level, ADAPTED);
    const last = lamp.$.exposure;
    const eased = std.mix(goal, last, std.exp(-std.max(suns.$.dt, 0) * 5));
    const now = std.select(eased, goal, suns.$.dt < 0 || last <= 0);
    const inside = SEEN / std.pow(std.max(luminance(whole), 1e-5), ADAPTED);
    lamp.$ = Lamp({
      first: vivid(lit),
      second: vivid(lit2),
      sky: whole,
      firstDisc,
      secondDisc,
      exposure: now,
      seen: std.sqrt(now * inside),
    });
  });

  const throughPipeline = root.createComputePipeline({ compute: bakeThrough });
  const bouncedPipeline = root.createComputePipeline({ compute: bakeBounced });
  const skyPipeline = root.createComputePipeline({ compute: bakeSky });
  const lampPipeline = root.createComputePipeline({ compute: sumLamp });
  let stale = true;
  /** The suns the sky was last baked for, and whether they have moved since. */
  let baked = '';
  let moved = true;

  return {
    skyAt,
    /** What the globe gives the room, for fragment shaders. */
    lamp: lamp.buffer.as('readonly'),
    /** Changes the planet; its tables bake in the next `record`. */
    write(next: AirValues) {
      air.write(next);
      stale = true;
    },
    suns,
    /** Moves the suns; the sky bakes again only when they have. */
    shine(next: d.InferInput<typeof Suns>) {
      const { dt: _, ...light } = next;
      const key = JSON.stringify(light);
      moved ||= key !== baked;
      baked = key;
      suns.write(next);
    },
    /** Bakes what changed, then the sky and the lamp's light. */
    record(frame: Frame) {
      const pass = frame.encoder.beginComputePass();
      if (stale) {
        throughPipeline.with(pass).dispatchWorkgroups(THROUGH.x / 8, THROUGH.y / 8);
        bouncedPipeline.with(pass).dispatchWorkgroups(BOUNCED.x / 8, BOUNCED.y / 8);
        stale = false;
        moved = true;
      }
      if (moved) skyPipeline.with(pass).dispatchWorkgroups(SKY.x / 8, SKY.y / 8);
      moved = false;
      lampPipeline.with(pass).dispatchWorkgroups(1);
      pass.end();
    },
  };
}

export type SkyTables = ReturnType<typeof createAir>;
