import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import {
  Air,
  climb,
  DEPTH,
  GROUND,
  mediumAt,
  mixAir,
  phaseMie,
  phaseRayleigh,
  toGround,
  TOP,
  toTop,
  type AirMix,
} from './air.ts';

const FORMAT = 'rgba16float';
const WORKGROUP = 8;
const TRANSMITTANCE = { width: 256, height: 64, steps: 40 };
const BOUNCES = { size: 32, around: 8, up: 8, steps: 20 };
const SKY = { width: 192, height: 128, steps: 32 };
/** Light the whole sky sheds, by the sun's height: up-facing, then facing the sun, then away. */
const SKYLIGHT = { width: 128, height: 3, around: 12, up: 6, steps: 14 };
/** Kilometres above the ground that the clouds, and the eye, are at. */
export const ALTITUDE = 1.6;
/** Distance in kilometres from the planet's centre to the horizon of the top of its air. */
const HORIZON = Math.sqrt((TOP - GROUND) * (TOP + GROUND));
/** Half the sun's disc, in the sine of its height, over which it sets. */
const SETTING = 0.012;

/**
 * A planet's air after Hillaire 2020: tables of transmittance, of light scattered many times, of
 * the sky from `ALTITUDE` and of the light that sky sheds. The sky bakes when the sun moves, the
 * others only when the air changes.
 */
export function createAtmosphere(root: TgpuRoot, mix: AirMix) {
  const air = root.createUniform(Air, mixAir(mix));
  /** The sine of the sun's height over the horizon. */
  const sun = root.createUniform(d.f32, 0);
  const table = (width: number, height: number) => {
    const texture = root
      .createTexture({ size: [width, height], format: FORMAT })
      .$usage('storage', 'sampled');
    return {
      texture,
      read: texture.createView(d.texture2d(d.f32)),
      write: texture.createView(d.textureStorage2d(FORMAT, 'write-only')),
    };
  };
  const transmittance = table(TRANSMITTANCE.width, TRANSMITTANCE.height);
  const bounces = table(BOUNCES.size, BOUNCES.size);
  const sky = table(SKY.width, SKY.height);
  const skylight = table(SKYLIGHT.width, SKYLIGHT.height);
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  /** The share of light left after the air between `altitude` and space, along `mu`. */
  const throughAir = (altitude: number, mu: number) => {
    'use gpu';
    const h = std.clamp(altitude, 0, DEPTH);
    const rho = std.sqrt(h * (2 * GROUND + h));
    const least = DEPTH - h;
    const u = (toTop(h, mu) - least) / (rho + HORIZON - least);
    const size = d.vec2f(TRANSMITTANCE.width, TRANSMITTANCE.height);
    const uv = (d.vec2f(std.saturate(u), rho / HORIZON) * (size - 1) + 0.5) / size;
    return std.textureSampleLevel(transmittance.read.$, smooth.$, uv, 0).xyz;
  };

  /** Sunlight at `altitude` for a sun whose height has this `sine`: 1 in space, 0 once set. */
  const sunlight = (altitude: number, mu: number) => {
    'use gpu';
    const h = std.max(altitude, 0.001);
    const dip = -std.sqrt(h * (2 * GROUND + h)) / (GROUND + h);
    return throughAir(h, std.max(mu, dip)) * std.smoothstep(dip - SETTING, dip + SETTING, mu);
  };

  const manyTimes = (altitude: number, mu: number) => {
    'use gpu';
    const at = d.vec2f(mu * 0.5 + 0.5, std.saturate(altitude / DEPTH));
    const uv = (at * (BOUNCES.size - 1) + 0.5) / BOUNCES.size;
    return std.textureSampleLevel(bounces.read.$, smooth.$, uv, 0).xyz;
  };

  /**
   * Light that reaches the eye along a ray through the air, from a sun at `mu`. `along` is the
   * ray's direction with the sun over +x.
   */
  const gather = (altitude: number, along: d.v3f, mu: number, steps: number) => {
    'use gpu';
    const ground = toGround(altitude, along.y);
    const end = std.select(ground, toTop(altitude, along.y), ground < 0);
    const toSun = d.vec3f(std.sqrt(std.max(0, 1 - mu * mu)), mu, 0);
    const cos = std.dot(along, toSun);
    const rayleigh = phaseRayleigh(cos);
    const mie = phaseMie(cos, air.$.forward);

    let light = d.vec3f();
    let left = d.vec3f(1);
    let before = d.f32(0);
    for (let i = d.u32(0); i < steps; i++) {
      // Short steps near the eye, where the air is thick
      const share = (d.f32(i) + 1) / d.f32(steps);
      const after = end * share * share;
      const t = (before + after) * 0.5;
      const step = after - before;
      before = after;
      const h = std.max(0, climb(altitude, along.y, t));
      const up = (GROUND + altitude + along.y * t) / (GROUND + h);
      const muHere = std.clamp(up * mu + (along.x * t * toSun.x) / (GROUND + h), -1, 1);
      const medium = mediumAt(air.$, h);
      const once = (medium.rayleigh * rayleigh + medium.mie * mie) * sunlight(h, muHere);
      const again = (medium.rayleigh + medium.mie) * manyTimes(h, muHere);
      const through = std.exp(medium.extinction * -step);
      const source = (once + again) / std.max(medium.extinction, d.vec3f(1e-7));
      light += left * source * (1 - through);
      left *= through;
    }
    if (ground >= 0) {
      light += left * sunlight(d.f32(0), mu) * (std.max(mu, 0) * air.$.albedo * (1 / Math.PI));
    }
    return light;
  };

  const bakeTransmittance = tgpu.computeFn({
    workgroupSize: [WORKGROUP, WORKGROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const size = d.vec2f(TRANSMITTANCE.width, TRANSMITTANCE.height);
    const at = d.vec2f(gid.xy) / (size - 1);
    const rho = HORIZON * at.y;
    const h = std.clamp((rho * rho) / (std.sqrt(rho * rho + GROUND * GROUND) + GROUND), 0, DEPTH);
    const least = DEPTH - h;
    const reach = std.max(0.001, least + at.x * (rho + HORIZON - least));
    const mu = std.clamp(
      ((DEPTH - h) * (TOP + GROUND + h) - reach * reach) / (2 * (GROUND + h) * reach),
      -1,
      1,
    );
    const step = reach / TRANSMITTANCE.steps;
    let depth = d.vec3f();
    for (let i = d.u32(0); i < TRANSMITTANCE.steps; i++) {
      depth += mediumAt(air.$, climb(h, mu, (d.f32(i) + 0.5) * step)).extinction * step;
    }
    std.textureStore(transmittance.write.$, gid.xy, d.vec4f(std.exp(depth * -1), 1));
  });

  const bakeBounces = tgpu.computeFn({
    workgroupSize: [WORKGROUP, WORKGROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const at = d.vec2f(gid.xy) / (BOUNCES.size - 1);
    const mu = at.x * 2 - 1;
    const h = std.max(0.01, at.y * DEPTH * 0.999);
    const toSun = d.vec3f(std.sqrt(std.max(0, 1 - mu * mu)), mu, 0);
    let twice = d.vec3f();
    let share = d.vec3f();
    const rays = BOUNCES.around * BOUNCES.up;
    for (let k = d.u32(0); k < d.u32(rays); k++) {
      const turn = ((d.f32(k % BOUNCES.around) + 0.5) / BOUNCES.around) * 2 * Math.PI;
      const y = ((d.f32(std.intdiv(k, BOUNCES.around)) + 0.5) / BOUNCES.up) * 2 - 1;
      const out = std.sqrt(1 - y * y);
      const along = d.vec3f(std.cos(turn) * out, y, std.sin(turn) * out);
      const ground = toGround(h, along.y);
      const end = std.select(ground, toTop(h, along.y), ground < 0);
      const step = end / BOUNCES.steps;
      let left = d.vec3f(1);
      for (let i = d.u32(0); i < BOUNCES.steps; i++) {
        const t = (d.f32(i) + 0.5) * step;
        const here = std.max(0, climb(h, along.y, t));
        const up = (GROUND + h + along.y * t) / (GROUND + here);
        const muHere = std.clamp(up * mu + (along.x * t * toSun.x) / (GROUND + here), -1, 1);
        const medium = mediumAt(air.$, here);
        const scatters = medium.rayleigh + medium.mie;
        const through = std.exp(medium.extinction * -step);
        const kept = (left * (1 - through)) / std.max(medium.extinction, d.vec3f(1e-7));
        twice += kept * scatters * sunlight(here, muHere) * (1 / (4 * Math.PI));
        share += kept * scatters;
        left *= through;
      }
      if (ground >= 0) {
        twice += left * sunlight(d.f32(0), mu) * (std.max(mu, 0) * air.$.albedo * (1 / Math.PI));
      }
    }
    // Every further bounce keeps the same share, a geometric series
    const all = twice / rays / (1 - std.min(share / rays, d.vec3f(0.97)));
    std.textureStore(bounces.write.$, gid.xy, d.vec4f(all, 1));
  });

  const bakeSky = tgpu.computeFn({
    workgroupSize: [WORKGROUP, WORKGROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const at = d.vec2f(gid.xy) / (d.vec2f(SKY.width, SKY.height) - 1);
    // Texels crowd round the horizon and round the sun's side
    const v = at.y * 2 - 1;
    const pitch = std.sign(v) * v * v * (Math.PI / 2);
    const turn = at.x * at.x * Math.PI;
    const out = std.cos(pitch);
    const along = d.vec3f(std.cos(turn) * out, std.sin(pitch), std.sin(turn) * out);
    std.textureStore(
      sky.write.$,
      gid.xy,
      d.vec4f(gather(ALTITUDE, along, sun.$, d.u32(SKY.steps)), 1),
    );
  });

  const bakeSkylight = tgpu.computeFn({
    workgroupSize: [WORKGROUP, WORKGROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.y >= SKYLIGHT.height) return;
    const at = (d.f32(gid.x) / (SKYLIGHT.width - 1)) * 2 - 1;
    const mu = std.sign(at) * at * at;
    let sum = d.vec3f();
    const rays = SKYLIGHT.around * SKYLIGHT.up;
    for (let k = d.u32(0); k < d.u32(rays); k++) {
      const turn = ((d.f32(k % SKYLIGHT.around) + 0.5) / SKYLIGHT.around) * 2 * Math.PI;
      const y = (d.f32(std.intdiv(k, SKYLIGHT.around)) + 0.5) / SKYLIGHT.up;
      const out = std.sqrt(1 - y * y);
      const along = d.vec3f(std.cos(turn) * out, y, std.sin(turn) * out);
      const facing = std.select(std.select(-along.x, along.x, gid.y === 1), along.y, gid.y === 0);
      sum += gather(ALTITUDE, along, mu, d.u32(SKYLIGHT.steps)) * (std.max(0, facing) * 2);
    }
    std.textureStore(skylight.write.$, gid.xy, d.vec4f(sum / rays, 1));
  });

  const transmittancePipeline = root.createComputePipeline({ compute: bakeTransmittance });
  const bouncesPipeline = root.createComputePipeline({ compute: bakeBounces });
  const skylightPipeline = root.createComputePipeline({ compute: bakeSkylight });
  const skyPipeline = root.createComputePipeline({ compute: bakeSky });
  let made = { ...mix };
  let stale = true;
  let height = Infinity;

  return {
    sunlight,

    /** The sky towards `along`, a unit vector with the sun over +x. */
    skyAt: (along: d.v3f) => {
      'use gpu';
      const pitch = std.asin(std.clamp(along.y, -1, 1));
      const v = std.sign(pitch) * std.sqrt(std.abs(pitch) / (Math.PI / 2));
      const turn = std.abs(std.atan2(along.z, along.x + 1e-6));
      const size = d.vec2f(SKY.width, SKY.height);
      const uv = (d.vec2f(std.sqrt(turn / Math.PI), v * 0.5 + 0.5) * (size - 1) + 0.5) / size;
      return std.textureSampleLevel(sky.read.$, smooth.$, uv, 0).xyz;
    },

    /**
     * Light the sky sheds on a white surface under a sun at `mu`, as reflected radiance. `up` is
     * the upward part of the surface's normal and `facing` its part towards the sun.
     */
    skylight: (mu: number, up: number, facing: number) => {
      'use gpu';
      const u = std.sign(mu) * std.sqrt(std.abs(mu)) * 0.5 + 0.5;
      const x = (u * (SKYLIGHT.width - 1) + 0.5) / SKYLIGHT.width;
      const row = d.f32(1 / SKYLIGHT.height);
      const above = std.textureSampleLevel(skylight.read.$, smooth.$, d.vec2f(x, row * 0.5), 0);
      const lit = std.textureSampleLevel(skylight.read.$, smooth.$, d.vec2f(x, row * 1.5), 0);
      const dark = std.textureSampleLevel(skylight.read.$, smooth.$, d.vec2f(x, row * 2.5), 0);
      const side = std.mix(dark.xyz, lit.xyz, facing * 0.5 + 0.5);
      return std.mix(side, above.xyz, std.saturate(up * 0.6 + 0.3));
    },

    /** Haze close by, whose light has scattered more than once and lost some of its aim. */
    phase: (cos: number) => {
      'use gpu';
      return phaseMie(cos, air.$.forward * 0.72);
    },

    /** Changes the air, which bakes again at the next `bake`. */
    setAir(next: AirMix) {
      const haze = Math.fround(next.haze);
      const venus = Math.fround(next.venus);
      if (haze === made.haze && venus === made.venus) return;
      made = { haze, venus };
      air.write(mixAir(next));
      stale = true;
    },

    /** Bakes the sky for a sun whose height has this `sine`, and the air's tables if it changed. */
    bake(pass: TgpuComputePass, sine: number) {
      const mu = Math.fround(sine);
      if (!stale && mu === height) return;
      height = mu;
      sun.write(mu);
      if (stale) {
        pass.setPipeline(transmittancePipeline);
        pass.dispatchWorkgroups(TRANSMITTANCE.width / WORKGROUP, TRANSMITTANCE.height / WORKGROUP);
        pass.setPipeline(bouncesPipeline);
        pass.dispatchWorkgroups(BOUNCES.size / WORKGROUP, BOUNCES.size / WORKGROUP);
        pass.setPipeline(skylightPipeline);
        pass.dispatchWorkgroups(SKYLIGHT.width / WORKGROUP, 1);
        stale = false;
      }
      pass.setPipeline(skyPipeline);
      pass.dispatchWorkgroups(SKY.width / WORKGROUP, SKY.height / WORKGROUP);
    },
  };
}

export type Atmosphere = ReturnType<typeof createAtmosphere>;
