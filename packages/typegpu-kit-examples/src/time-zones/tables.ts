// The one set of tables all nine skies are read from, baked in compute after Hillaire's method:
// what the air lets through, what it scatters more than once, the sky for every sun height, and
// the light and exposure each sky gives a room. Only a change of haze bakes them again

import type { Scope } from '@typegpu/kit';
import { d, std, tgpu, type TgpuComputePass, type TgpuUniform } from 'typegpu';
import {
  densityAt,
  directionOf,
  HEIGHT,
  GROUND,
  grounded,
  lossOf,
  MIE,
  miePhase,
  RAYLEIGH,
  rayleighPhase,
  scatteredUv,
  sunHeightAt,
  sunPlace,
  TOP,
  transmittanceRay,
  transmittanceUv,
  twilightGain,
  wayTo,
} from './air.ts';
import { DEGREE } from './palette.ts';

const HDR = 'rgba16float';
/** The sun's angular radius, over which it sinks behind the ground. */
const SUN_RADIUS = 0.267 * DEGREE;
const CLEAR = { width: 256, height: 64, steps: 40 };
const AGAIN = { width: 64, height: 32, rays: 64, steps: 20 };
/** The sky's texels by bearing from the sun, height above the horizon and height of the sun. */
const SKY = { around: 32, up: 64, sun: 64, steps: 40 };
/** The share of light the ground sends back up. */
const ALBEDO = 0.3;
/** What the sky never falls under, from airglow, starlight and the town. */
const NIGHT = d.vec3f(0.55, 0.95, 2.1);

/** What a sky does to a room, for one height of the sun. */
export const Daylight = d.struct({
  /** The sky's light on level ground, over pi. */
  sky: d.vec3f,
  /** The share of sunlight that reaches the ground. */
  sun: d.vec3f,
  /** The sky's mean luminance, which exposure follows. */
  mean: d.f32,
});

export type Tables = ReturnType<typeof createTables>;

/** Makes the tables. `haze` scales the aerosols of a clear day. */
export function createTables(root: Scope, haze: TgpuUniform<d.F32>) {
  const clear = root
    .createTexture({ size: [CLEAR.width, CLEAR.height], format: HDR })
    .$usage('sampled', 'storage');
  const again = root
    .createTexture({ size: [AGAIN.width, AGAIN.height], format: HDR })
    .$usage('sampled', 'storage');
  const volume = () =>
    root
      .createTexture({ size: [SKY.around, SKY.up, SKY.sun], dimension: '3d', format: HDR })
      .$usage('sampled', 'storage');
  // Without their phases, which are sharper than the texels, and apart, since each has its own
  const air = volume();
  const aerosol = volume();
  const diffuse = volume();
  const daylight = root.createBuffer(d.arrayOf(Daylight, SKY.sun)).$usage('storage');

  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const clearRead = clear.createView(d.texture2d(d.f32));
  const againRead = again.createView(d.texture2d(d.f32));
  const airRead = air.createView(d.texture3d(d.f32));
  const aerosolRead = aerosol.createView(d.texture3d(d.f32));
  const diffuseRead = diffuse.createView(d.texture3d(d.f32));
  const clearWrite = clear.createView(d.textureStorage2d(HDR));
  const againWrite = again.createView(d.textureStorage2d(HDR));
  const airWrite = air.createView(d.textureStorage3d(HDR));
  const aerosolWrite = aerosol.createView(d.textureStorage3d(HDR));
  const diffuseWrite = diffuse.createView(d.textureStorage3d(HDR));
  const daylightWrite = daylight.as('mutable');
  const daylightRead = daylight.as('readonly');

  /** The sunlight left at radius `r`, none once the whole disc is behind the ground. */
  const sunlit = (r: number, mu: number) => {
    'use gpu';
    const horizon = -std.sqrt(std.max(0, 1 - (GROUND / r) ** 2));
    const shown = std.smoothstep(-SUN_RADIUS, SUN_RADIUS, mu - horizon);
    // Along the horizon at the lowest, where the table's rays end
    const uv = transmittanceUv(r, std.max(mu, horizon + 1e-4));
    return std.textureSampleLevel(clearRead.$, smooth.$, uv, 0).xyz * shown;
  };

  const scattered = (r: number, mu: number) => {
    'use gpu';
    return std.textureSampleLevel(againRead.$, smooth.$, scatteredUv(r, mu), 0).xyz;
  };

  const bakeClear = tgpu.computeFn({
    workgroupSize: [8, 8],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= CLEAR.width || gid.y >= CLEAR.height) {
      return;
    }
    const uv = (d.vec2f(gid.xy) + 0.5) / d.vec2f(CLEAR.width, CLEAR.height);
    const ray = transmittanceRay(uv);
    const step = std.max(0, wayTo(ray.x, ray.y, TOP)) / CLEAR.steps;
    let depth = d.vec3f();
    for (let i = 0; i < CLEAR.steps; i++) {
      const t = (d.f32(i) + 0.5) * step;
      const r = std.sqrt(ray.x * ray.x + t * t + 2 * ray.x * ray.y * t);
      depth += lossOf(densityAt(r - GROUND), haze.$) * step;
    }
    std.textureStore(clearWrite.$, gid.xy, d.vec4f(std.exp(depth * -1), 1));
  });

  const bakeAgain = tgpu.computeFn({
    workgroupSize: [8, 8],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= AGAIN.width || gid.y >= AGAIN.height) {
      return;
    }
    const uv = (d.vec2f(gid.xy) + 0.5) / d.vec2f(AGAIN.width, AGAIN.height);
    const signed = uv.x * 2 - 1;
    const mu = signed * std.abs(signed);
    const r = GROUND + 0.01 + uv.y * (TOP - GROUND - 0.02);
    const sun = d.vec3f(std.sqrt(std.max(0, 1 - mu * mu)), mu, 0);
    const start = d.vec3f(0, r, 0);
    let light = d.vec3f();
    let share = d.vec3f();
    for (let i = 0; i < AGAIN.rays; i++) {
      // Evenly over the sphere, along a golden spiral
      const y = 1 - (2 * (d.f32(i) + 0.5)) / AGAIN.rays;
      const turn = d.f32(i) * 2.399963;
      const out = std.sqrt(1 - y * y);
      const ray = d.vec3f(out * std.cos(turn), y, out * std.sin(turn));
      const down = grounded(r, y);
      const reach = std.max(0, wayTo(r, y, d.f32(std.select(TOP, GROUND, down))));
      const step = reach / AGAIN.steps;
      let left = d.vec3f(1);
      for (let k = 0; k < AGAIN.steps; k++) {
        const place = start + ray * ((d.f32(k) + 0.5) * step);
        const here = std.length(place);
        const density = densityAt(here - GROUND);
        const loss = lossOf(density, haze.$);
        const scatter = RAYLEIGH * density.x + MIE.scatter * haze.$ * density.y;
        const passed = std.exp(loss * -step);
        const kept = (left * (1 - passed)) / std.max(loss, d.vec3f(1e-9));
        light += (kept * scatter * sunlit(here, std.dot(place, sun) / here)) / (4 * Math.PI);
        share += kept * scatter;
        left *= passed;
      }
      if (down) {
        const floor = std.normalize(start + ray * reach);
        const facing = std.dot(floor, sun);
        light += (left * sunlit(GROUND + 0.01, facing) * std.max(facing, 0) * ALBEDO) / Math.PI;
      }
    }
    const whole = light / AGAIN.rays / (1 - share / AGAIN.rays);
    std.textureStore(againWrite.$, gid.xy, d.vec4f(whole, 1));
  });

  const bakeSky = tgpu.computeFn({
    workgroupSize: [4, 4, 4],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= SKY.around || gid.y >= SKY.up || gid.z >= SKY.sun) {
      return;
    }
    const place = d.vec3f(gid) / (d.vec3f(SKY.around, SKY.up, SKY.sun) - 1);
    const height = sunHeightAt(place.z);
    const sun = directionOf(height, 0);
    const ray = directionOf(place.y * place.y * 90, place.x * 180);
    const start = d.vec3f(0, GROUND + HEIGHT, 0);
    const reach = wayTo(GROUND + HEIGHT, ray.y, TOP);
    let left = d.vec3f(1);
    let byAir = d.vec3f();
    let byAerosol = d.vec3f();
    let byBoth = d.vec3f();
    let from = d.f32(0);
    for (let i = 0; i < SKY.steps; i++) {
      const share = (d.f32(i) + 1) / SKY.steps;
      // Short steps near the eye, where the air is thick
      const to = reach * share * share;
      const step = to - from;
      const at = start + ray * (from + step * 0.5);
      from = to;
      const r = std.length(at);
      const mu = std.dot(at, sun) / r;
      const density = densityAt(r - GROUND);
      const loss = lossOf(density, haze.$);
      const passed = std.exp(loss * -step);
      const kept = (left * (1 - passed)) / std.max(loss, d.vec3f(1e-9));
      const light = sunlit(r, mu) * kept;
      const ofAir = RAYLEIGH * density.x;
      const ofAerosol = MIE.scatter * haze.$ * density.y;
      byAir += light * ofAir;
      byAerosol += light * ofAerosol;
      byBoth += scattered(r, mu) * kept * (ofAir + ofAerosol);
      left *= passed;
    }
    const gain = twilightGain(height);
    std.textureStore(airWrite.$, gid, d.vec4f(byAir * gain, 1));
    std.textureStore(aerosolWrite.$, gid, d.vec4f(byAerosol * gain, 1));
    std.textureStore(diffuseWrite.$, gid, d.vec4f(byBoth * gain, 1));
  });

  /** Where a view `up` degrees high and `around` degrees from the sun lies in the sky's tables. */
  const skyUv = tgpu.fn(
    [d.f32, d.f32, d.f32],
    d.vec3f,
  )((up, around, sunHeight) => {
    'use gpu';
    const size = d.vec3f(SKY.around, SKY.up, SKY.sun);
    const place = d.vec3f(
      std.abs(around) / 180,
      std.sqrt(std.saturate(up / 90)),
      sunPlace(sunHeight),
    );
    return (place * (size - 1) + 0.5) / size;
  });

  /**
   * The sky's light, where the sun outside the air is 1: `up` degrees above the horizon and
   * `around`, from -180 to 180, degrees from the sun's bearing.
   */
  const skyAt = tgpu.fn(
    [d.f32, d.f32, d.f32],
    d.vec3f,
  )((up, around, sunHeight) => {
    'use gpu';
    const uv = skyUv(up, around, sunHeight);
    const cosine = std.dot(directionOf(up, around), directionOf(sunHeight, 0));
    const byAir = std.textureSampleLevel(airRead.$, smooth.$, uv, 0).xyz;
    const byAerosol = std.textureSampleLevel(aerosolRead.$, smooth.$, uv, 0).xyz;
    const byBoth = std.textureSampleLevel(diffuseRead.$, smooth.$, uv, 0).xyz;
    const light = byAir * rayleighPhase(cosine) + byAerosol * miePhase(cosine) + byBoth;
    return light / twilightGain(sunHeight) + NIGHT * 1e-6;
  });

  const bakeDaylight = tgpu.computeFn({
    workgroupSize: [16],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= SKY.sun) {
      return;
    }
    const height = sunHeightAt(d.f32(gid.x) / (SKY.sun - 1));
    let sum = d.vec3f();
    let level = d.vec3f();
    for (let k = 0; k < 6; k++) {
      for (let i = 0; i < 8; i++) {
        // Six bands of equal area over the dome
        const up = std.asin((d.f32(k) + 0.5) / 6) / DEGREE;
        const light = skyAt(up, (d.f32(i) + 0.5) * 22.5, height);
        sum += light;
        level += light * ((2 * (d.f32(k) + 0.5)) / 6);
      }
    }
    daylightWrite.$[gid.x] = Daylight({
      sky: level / 48,
      sun: sunlit(GROUND + HEIGHT, std.sin(height * DEGREE)),
      mean: std.dot(sum / 48, d.vec3f(0.2126, 0.7152, 0.0722)),
    });
  });

  /** The light of a sky on a room, for a sun `height` degrees up. */
  const daylightAt = (height: number) => {
    'use gpu';
    const at = sunPlace(height) * (SKY.sun - 1);
    const low = d.u32(std.min(at, SKY.sun - 2));
    const share = at - d.f32(low);
    const a = daylightRead.$[low];
    const b = daylightRead.$[low + 1];
    return Daylight({
      sky: std.mix(a.sky, b.sky, share),
      sun: std.mix(a.sun, b.sun, share),
      // Between orders of magnitude, so exposure glides through dusk
      mean: std.exp(std.mix(std.log(a.mean), std.log(b.mean), share)),
    });
  };

  const kernels = [
    [root.createComputePipeline({ compute: bakeClear }), CLEAR.width / 8, CLEAR.height / 8, 1],
    [root.createComputePipeline({ compute: bakeAgain }), AGAIN.width / 8, AGAIN.height / 8, 1],
    [root.createComputePipeline({ compute: bakeSky }), SKY.around / 4, SKY.up / 4, SKY.sun / 4],
    [root.createComputePipeline({ compute: bakeDaylight }), Math.ceil(SKY.sun / 16), 1, 1],
  ] as const;

  return {
    skyAt,
    daylightAt,

    /** Bakes every table, each from the ones before it. */
    bake(pass: TgpuComputePass) {
      for (const [pipeline, x, y, z] of kernels) {
        pass.setPipeline(pipeline);
        pass.dispatchWorkgroups(x, y, z);
      }
    },
  };
}
