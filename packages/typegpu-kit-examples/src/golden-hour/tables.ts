import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import {
  ALBEDO,
  CROWN,
  GROUND,
  heightAlong,
  horizonOf,
  horizonSquared,
  mediumAt,
  miePhase,
  rayleighPhase,
  SUN_RADIUS,
  throughAir,
  toGround,
  TOP,
} from './medium.ts';

const CLEAR_SIZE = d.vec2f(256, 64);
const MANY_SIZE = 32;
const CLEAR_STEPS = 40;
const MANY_STEPS = 20;
/** Light is stored this many times brighter, or half floats would show steps at night. */
export const LIFT = 2048;
export const RINGS = 8;
export const TILE = 8;

const Settings = d.struct({
  sun: d.vec3f,
  haze: d.f32,
  /** The eye's height above the ground in kilometres. */
  eye: d.f32,
});

/** The tables that hold wherever the eye is: what gets through the air, and what scatters often. */
export function createTables(root: TgpuRoot) {
  const settings = root.createUniform(Settings, { sun: d.vec3f(0, 1, 0), haze: 1, eye: 0.003 });
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const table = (width: number, height: number) => {
    const texture = root
      .createTexture({ size: [width, height], format: 'rgba16float' })
      .$usage('sampled', 'storage');
    return {
      into: texture.createView(d.textureStorage2d('rgba16float', 'write-only')),
      from: texture.createView(d.texture2d(d.f32)),
    };
  };
  const clear = table(CLEAR_SIZE.x, CLEAR_SIZE.y);
  const many = table(MANY_SIZE, MANY_SIZE);

  /** The share of light that reaches height `h` from outside the air, along cosine `mu`. */
  const clearTo = (h: number, mu: number) => {
    'use gpu';
    const height = std.clamp(h, 0, TOP);
    const r = GROUND + height;
    const far = std.sqrt(d.f32(TOP * (CROWN + GROUND)));
    const rho = std.sqrt(horizonSquared(height));
    const b = r * mu;
    const reach = -b + std.sqrt(std.max(b * b + (TOP - height) * (CROWN + r), 0));
    const least = TOP - height;
    const uv = d.vec2f((reach - least) / std.max(rho + far - least, 1e-3), rho / far);
    const at = (uv * (CLEAR_SIZE - 1) + 0.5) / CLEAR_SIZE;
    return std.textureSampleLevel(clear.from.$, smooth.$, at, 0).xyz;
  };

  /** Sunlight at height `h` where the sun stands at cosine `mu`, none once the ground hides it. */
  const sunAt = (h: number, mu: number) => {
    'use gpu';
    const edge = horizonOf(std.max(h, 0));
    const shown = std.smoothstep(edge - SUN_RADIUS, edge + SUN_RADIUS, mu);
    return clearTo(h, std.max(mu, edge)) * shown;
  };

  /** The share of light that crosses `t` kilometres of air from height `h` along cosine `mu`. */
  const clearOver = (h: number, mu: number, t: number) => {
    'use gpu';
    const h1 = heightAlong(h, mu, t);
    const mu1 = ((GROUND + h) * mu + t) / (GROUND + h1);
    // Read upwards, where the table is exact
    const down = mu < horizonOf(h);
    const from = clearTo(std.select(h, h1, down), std.select(mu, -mu1, down));
    const to = clearTo(std.select(h1, h, down), std.select(mu1, -mu, down));
    return std.saturate(from / std.max(to, d.vec3f(1e-6)));
  };

  const manyAt = (h: number, mu: number) => {
    'use gpu';
    const uv = d.vec2f(mu * 0.5 + 0.5, std.saturate(h / TOP));
    const at = (uv * (MANY_SIZE - 1) + 0.5) / MANY_SIZE;
    return std.textureSampleLevel(many.from.$, smooth.$, at, 0).xyz / LIFT;
  };

  /**
   * Light scattered towards height `h` along cosine `mu`, with the sun at `sunMu` and `cosine`
   * from the ray, in `steps` bunched near the eye while it is in the air.
   */
  const scattered = (h: number, mu: number, sunMu: number, cosine: number, steps: number) => {
    'use gpu';
    const air = throughAir(h, mu);
    const ground = toGround(h, mu);
    const start = air.x;
    const end = std.select(air.y, ground, ground > 0);
    let light = d.vec3f();
    if (end <= start) {
      return light;
    }
    const bunch = std.mix(2.2, 1, std.saturate(h / 70));
    const phaseR = rayleighPhase(cosine);
    const phaseM = miePhase(cosine);
    let through = d.vec3f(1);
    let before = d.f32(0);
    for (let i = 0; i < steps; i++) {
      const share = std.pow((d.f32(i) + 1) / d.f32(steps), bunch);
      const step = (share - before) * (end - start);
      const t = start + (share + before) * 0.5 * (end - start);
      before = share;
      const height = heightAlong(h, mu, t);
      const medium = mediumAt(height, settings.$.haze);
      const sun = ((GROUND + h) * sunMu + t * cosine) / (GROUND + height);
      const source =
        sunAt(height, sun) * (medium.rayleigh * phaseR + medium.mie * phaseM) +
        manyAt(height, sun) * (medium.rayleigh + medium.mie);
      const kept = std.exp(medium.extinction * -step);
      light += (through * source * (1 - kept)) / std.max(medium.extinction, d.vec3f(1e-9));
      through *= kept;
    }
    return light;
  };

  const bakeClear = tgpu.computeFn({
    workgroupSize: [TILE, TILE],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const uv = d.vec2f(gid.xy) / (CLEAR_SIZE - 1);
    const far = std.sqrt(d.f32(TOP * (CROWN + GROUND)));
    const rho = far * uv.y;
    const c = rho * rho;
    const h = c / (std.sqrt(GROUND * GROUND + c) + GROUND);
    const r = GROUND + h;
    const least = TOP - h;
    const reach = least + uv.x * (rho + far - least);
    let mu = d.f32(1);
    if (reach > 0) {
      mu = std.clamp((far * far - c - reach * reach) / (2 * r * reach), -1, 1);
    }
    const step = reach / CLEAR_STEPS;
    let depth = d.vec3f();
    for (let i = 0; i < CLEAR_STEPS; i++) {
      depth +=
        mediumAt(heightAlong(h, mu, (d.f32(i) + 0.5) * step), settings.$.haze).extinction * step;
    }
    std.textureStore(clear.into.$, gid.xy, d.vec4f(std.exp(depth * -1), 1));
  });

  /** Second and higher scattering orders, summed as a geometric series. */
  const bakeMany = tgpu.computeFn({
    workgroupSize: [TILE, TILE],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const uv = d.vec2f(gid.xy) / (MANY_SIZE - 1);
    const sunMu = uv.x * 2 - 1;
    const h = std.clamp(uv.y * TOP, 0.001, TOP - 0.01);
    let light = d.vec3f();
    let again = d.vec3f();
    for (let a = 0; a < RINGS; a++) {
      for (let b = 0; b < RINGS; b++) {
        const mu = 1 - (2 * (d.f32(a) + 0.5)) / RINGS;
        const phi = (2 * Math.PI * (d.f32(b) + 0.5)) / RINGS;
        const flat = std.sqrt(1 - mu * mu);
        const cosine = mu * sunMu + flat * std.sqrt(1 - sunMu * sunMu) * std.cos(phi);
        const ground = toGround(h, mu);
        const end = std.select(throughAir(h, mu).y, ground, ground > 0);
        const step = end / MANY_STEPS;
        let through = d.vec3f(1);
        for (let i = 0; i < MANY_STEPS; i++) {
          const t = (d.f32(i) + 0.5) * step;
          const height = heightAlong(h, mu, t);
          const medium = mediumAt(height, settings.$.haze);
          const sun = ((GROUND + h) * sunMu + t * cosine) / (GROUND + height);
          const kept = std.exp(medium.extinction * -step);
          const caught =
            (through * (medium.rayleigh + medium.mie) * (1 - kept)) /
            std.max(medium.extinction, d.vec3f(1e-9));
          light += (caught * sunAt(height, sun)) / (4 * Math.PI);
          again += caught;
          through *= kept;
        }
        if (ground > 0) {
          const sun = ((GROUND + h) * sunMu + end * cosine) / GROUND;
          light += (through * sunAt(d.f32(0), sun) * ALBEDO * std.saturate(sun)) / Math.PI;
        }
      }
    }
    const samples = d.f32(RINGS * RINGS);
    const escaped = d.vec3f(samples) - std.min(again, d.vec3f(RINGS * RINGS * 0.95));
    std.textureStore(many.into.$, gid.xy, d.vec4f((light / escaped) * LIFT, 1));
  });

  const clearPipeline = root.createComputePipeline({ compute: bakeClear });
  const manyPipeline = root.createComputePipeline({ compute: bakeMany });

  return {
    settings,
    smooth,
    table,
    clearTo,
    sunAt,
    clearOver,
    manyAt,
    scattered,
    bake(pass: TgpuComputePass) {
      clearPipeline.with(pass).dispatchWorkgroups(CLEAR_SIZE.x / TILE, CLEAR_SIZE.y / TILE);
      manyPipeline.with(pass).dispatchWorkgroups(MANY_SIZE / TILE, MANY_SIZE / TILE);
    },
  };
}
