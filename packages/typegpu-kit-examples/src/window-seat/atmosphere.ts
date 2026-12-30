import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';

// Hillaire 2020: transmittance and multiple scattering baked once, and a sky view per window,
// all in kilometres round a planet with a radius

const PI = Math.PI;
export const EARTH = 6360;
const TOP = 6460;
/** Kilometres above the sea the plane cruises at. */
export const CRUISE = 11;
const EYE = EARTH + CRUISE;

const RAYLEIGH = d.vec3f(5.802e-3, 13.558e-3, 33.1e-3);
const RAYLEIGH_HEIGHT = 8;
const MIE = 3.996e-3;
const MIE_EXTINCTION = 4.44e-3;
const MIE_HEIGHT = 1.2;
const MIE_G = 0.8;
const OZONE = d.vec3f(0.65e-3, 1.881e-3, 0.085e-3);
/** Share of sunlight the ground sends back into the air. */
const ALBEDO = 0.3;

const THROUGH = { width: 256, height: 64, steps: 40 };
const MULTI = { size: 32, rays: 64, steps: 20 };
export const VIEW = { width: 160, height: 128, steps: 28 };
const FORMAT = 'rgba16float';

/** The windows, each with a sky and a sun of its own. */
export const WINDOWS = 6;

/** Cosine from up of the horizon seen from the plane, which dips 3.4° below level. */
const HORIZON = -Math.sqrt(1 - (EARTH / EYE) ** 2);
const HORIZON_ANGLE = Math.acos(HORIZON);

/** What a window's sky view is baked from. */
export const Air = d.struct({
  /** Sine of the sun's height over the horizontal. */
  sun: d.align(16, d.f32),
  /** Multiplies the haze near the ground. */
  haze: d.f32,
});

/** Light lost a kilometre at height `h`, with `haze` times the usual dust. */
const extinctionAt = (h: number, haze: number) => {
  'use gpu';
  const ozone = std.max(1 - std.abs(h - 25) / 15, 0);
  return (
    RAYLEIGH * std.exp(-h / RAYLEIGH_HEIGHT) +
    d.vec3f(MIE_EXTINCTION * haze * std.exp(-h / MIE_HEIGHT)) +
    OZONE * ozone
  );
};

/** Distance along `mu`, the cosine from up, from radius `r` to the top of the air. */
const toTop = (r: number, mu: number) => {
  'use gpu';
  return -r * mu + std.sqrt(std.max(r * r * mu * mu - (r - TOP) * (r + TOP), 0));
};

/** Distance to the sphere of radius `floor` below, or -1 where the ray misses it. */
export const toSphere = (r: number, mu: number, floor: number) => {
  'use gpu';
  const disc = r * r * mu * mu - (r - floor) * (r + floor);
  if (mu >= 0 || disc < 0) return d.f32(-1);
  return -r * mu - std.sqrt(disc);
};

/** Cosine from up of the horizon at radius `r`. */
const horizonAt = (r: number) => {
  'use gpu';
  const ratio = EARTH / r;
  return -std.sqrt(std.max(1 - ratio * ratio, 0));
};

/** Hillaire's table coordinates: finer near the horizon, where the air path changes fastest. */
const throughUv = (r: number, mu: number) => {
  'use gpu';
  const reach = std.sqrt(TOP * TOP - EARTH * EARTH);
  const rho = std.sqrt(std.max((r - EARTH) * (r + EARTH), 0));
  const near = TOP - r;
  const far = rho + reach;
  const u = (toTop(r, mu) - near) / (far - near);
  return d.vec2f(u, rho / reach);
};

export type Atmosphere = ReturnType<typeof createAtmosphere>;

/**
 * The air behind every window. `bake` fills the two tables that never change, `record` redraws
 * the sky views, a layer a window, after a sun moves.
 */
export function createAtmosphere(root: TgpuRoot) {
  const through = root
    .createTexture({ size: [THROUGH.width, THROUGH.height], format: FORMAT })
    .$usage('sampled', 'storage');
  const multi = root
    .createTexture({ size: [MULTI.size, MULTI.size], format: FORMAT })
    .$usage('sampled', 'storage');
  const view = root
    .createTexture({ size: [VIEW.width, VIEW.height, WINDOWS], format: FORMAT })
    .$usage('sampled', 'storage');
  const throughOut = through.createView(d.textureStorage2d(FORMAT));
  const multiOut = multi.createView(d.textureStorage2d(FORMAT));
  const viewOut = view.createView(d.textureStorage2dArray(FORMAT));
  const throughView = through.createView();
  const multiView = multi.createView();
  const views = view.createView(d.texture2dArray(d.f32));
  const linear = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const round = root.createSampler({
    magFilter: 'linear',
    minFilter: 'linear',
    addressModeU: 'repeat',
  });
  const airs = root.createUniform(d.arrayOf(Air, WINDOWS));

  /** Share of light that crosses the air from radius `r` along `mu`, the ground aside. */
  const transmittance = (r: number, mu: number) => {
    'use gpu';
    return std.textureSampleLevel(throughView.$, linear.$, throughUv(r, mu), 0).xyz;
  };

  /** Sunlight reaching radius `r`, dimmed over the sun's half a degree as the ground covers it. */
  const sunlight = (r: number, mu: number) => {
    'use gpu';
    const edge = horizonAt(r);
    return transmittance(r, std.max(mu, edge)) * std.smoothstep(edge - 0.005, edge + 0.005, mu);
  };

  const bakeThrough = tgpu.computeFn({
    workgroupSize: [8, 8],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const size = d.vec2f(THROUGH.width, THROUGH.height);
    const uv = (d.vec2f(gid.xy) + 0.5) / size;
    const reach = std.sqrt(TOP * TOP - EARTH * EARTH);
    const rho = reach * uv.y;
    const r = std.sqrt(rho * rho + EARTH * EARTH);
    const near = TOP - r;
    const length = near + uv.x * (rho + reach - near);
    const mu = std.clamp((reach * reach - rho * rho - length * length) / (2 * r * length), -1, 1);
    const step = length / THROUGH.steps;
    let depth = d.vec3f();
    for (let i = d.u32(0); i < THROUGH.steps; i++) {
      const t = (d.f32(i) + 0.5) * step;
      depth += extinctionAt(std.sqrt(r * r + t * t + 2 * r * mu * t) - EARTH, d.f32(1)) * step;
    }
    std.textureStore(throughOut.$, gid.xy, d.vec4f(std.exp(depth * -1), 1));
  });

  const bakeMulti = tgpu.computeFn({
    workgroupSize: [8, 8],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    // Texel centres hold the ends of both ranges, as `again` reads them
    const uv = d.vec2f(gid.xy) / (MULTI.size - 1);
    const sunMu = uv.x * 2 - 1;
    const sunDir = d.vec3f(std.sqrt(std.max(1 - sunMu * sunMu, 0)), sunMu, 0);
    const r = EARTH + 0.02 + uv.y * (TOP - EARTH - 0.04);
    let second = d.vec3f();
    let share = d.vec3f();
    for (let k = d.u32(0); k < MULTI.rays; k++) {
      // A Fibonacci spiral spreads the rays evenly over the sphere
      const y = 1 - (2 * (d.f32(k) + 0.5)) / MULTI.rays;
      const turn = d.f32(k) * 2.399963;
      const flat = std.sqrt(1 - y * y);
      const dir = d.vec3f(std.cos(turn) * flat, y, std.sin(turn) * flat);
      const ground = toSphere(r, y, d.f32(EARTH));
      const length = std.select(toTop(r, y), ground, ground > 0);
      const step = length / MULTI.steps;
      let left = d.vec3f(1);
      for (let i = d.u32(0); i < MULTI.steps; i++) {
        const at = d.vec3f(0, r, 0) + dir * ((d.f32(i) + 0.5) * step);
        const radius = std.length(at);
        const h = radius - EARTH;
        const spread =
          RAYLEIGH * std.exp(-h / RAYLEIGH_HEIGHT) + d.vec3f(MIE * std.exp(-h / MIE_HEIGHT));
        const lost = extinctionAt(h, d.f32(1));
        const kept = std.exp(lost * -step);
        const held = (left - left * kept) / lost;
        second += held * spread * sunlight(radius, std.dot(at, sunDir) / radius) * (1 / (4 * PI));
        share += held * spread;
        left *= kept;
      }
      if (ground > 0) {
        const at = d.vec3f(0, r, 0) + dir * length;
        const mu = std.dot(at, sunDir) / EARTH;
        second += left * sunlight(d.f32(EARTH), mu) * (std.saturate(mu) * (ALBEDO / PI));
      }
    }
    const all = second / MULTI.rays;
    std.textureStore(multiOut.$, gid.xy, d.vec4f(all / (1 - share / MULTI.rays), 1));
  });

  /** Light scattered twice and more at height `h`, for sunlight of 1. */
  const again = (h: number, sunMu: number) => {
    'use gpu';
    const uv = d.vec2f(sunMu * 0.5 + 0.5, std.saturate(h / (TOP - EARTH)));
    return std.textureSampleLevel(
      multiView.$,
      linear.$,
      (uv * (MULTI.size - 1) + 0.5) / MULTI.size,
      0,
    ).xyz;
  };

  const bakeView = tgpu.computeFn({
    workgroupSize: [8, 8],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const air = airs.$[gid.z];
    const u = (d.f32(gid.x) + 0.5) / VIEW.width;
    const v = d.f32(gid.y) / (VIEW.height - 1);
    const around = u * 2 * PI;
    // Rows crowd towards the horizon from both sides
    const off = v * 2 - 1;
    const below = std.select(d.f32(HORIZON_ANGLE), PI - HORIZON_ANGLE, off > 0);
    const angle = HORIZON_ANGLE + std.sign(off) * off * off * below;
    const y = std.cos(angle);
    const flat = std.sin(angle);
    const dir = d.vec3f(std.cos(around) * flat, y, std.sin(around) * flat);
    const sunDir = d.vec3f(std.sqrt(std.max(1 - air.sun * air.sun, 0)), air.sun, 0);

    const mu = std.dot(dir, sunDir);
    const rayleighPhase = (3 / (16 * PI)) * (1 + mu * mu);
    const g2 = MIE_G * MIE_G;
    const miePhase =
      ((3 / (8 * PI)) * ((1 - g2) * (1 + mu * mu))) /
      ((2 + g2) * std.pow(std.max(1 + g2 - 2 * MIE_G * mu, 1e-4), 1.5));

    const ground = toSphere(d.f32(EYE), y, d.f32(EARTH));
    const length = std.select(toTop(d.f32(EYE), y), ground, ground > 0 && off > 0);
    let light = d.vec3f();
    let left = d.vec3f(1);
    for (let i = d.u32(0); i < VIEW.steps; i++) {
      const near = d.f32(i) / VIEW.steps;
      const far = d.f32(i + 1) / VIEW.steps;
      const t = length * (near + far) * (near + far) * 0.25;
      const step = length * (far * far - near * near);
      const at = d.vec3f(0, EYE, 0) + dir * t;
      const radius = std.length(at);
      const h = std.max(radius - EARTH, 0);
      const sunMu = std.dot(at, sunDir) / radius;
      const molecules = RAYLEIGH * std.exp(-h / RAYLEIGH_HEIGHT);
      const dust = MIE * air.haze * std.exp(-h / MIE_HEIGHT);
      const lost = extinctionAt(h, air.haze);
      const kept = std.exp(lost * -step);
      const once = (molecules * rayleighPhase + dust * miePhase) * sunlight(radius, sunMu);
      const source = once + (molecules + dust) * again(h, sunMu);
      light += (left * source * (1 - kept)) / lost;
      left *= kept;
    }
    std.textureStore(viewOut.$, gid.xy, gid.z, d.vec4f(light, 1));
  });

  /**
   * Sky light from `dir`, with `y` up, for window `index` with its sun towards `sun`, for
   * sunlight of 1 above the air. Holds the haze in front of the ground below the horizon.
   */
  const skyAt = (index: number, dir: d.v3f, sun: d.v3f) => {
    'use gpu';
    const angle = std.acos(std.clamp(dir.y, -1, 1));
    const off = angle - HORIZON_ANGLE;
    const below = std.select(d.f32(HORIZON_ANGLE), PI - HORIZON_ANGLE, off > 0);
    const v = 0.5 + 0.5 * std.sign(off) * std.sqrt(std.abs(off) / below);
    const flat = dir.xz;
    const sunFlat = sun.xz;
    const turned = std.atan2(
      sunFlat.x * flat.y - sunFlat.y * flat.x,
      std.dot(sunFlat, flat) + 1e-6,
    );
    const u = std.fract(turned / (2 * PI) + 1);
    const row = (v * (VIEW.height - 1) + 0.5) / VIEW.height;
    return std.textureSampleLevel(views.$, round.$, d.vec2f(u, row), index, 0).xyz;
  };

  const throughPipeline = root.createComputePipeline({ compute: bakeThrough });
  const multiPipeline = root.createComputePipeline({ compute: bakeMulti });
  const viewPipeline = root.createComputePipeline({ compute: bakeView });

  return {
    airs,
    skyAt,
    sunlight,
    transmittance,

    /** Records the two tables that never change. */
    bake(pass: TgpuComputePass) {
      throughPipeline.with(pass).dispatchWorkgroups(THROUGH.width / 8, THROUGH.height / 8);
      multiPipeline.with(pass).dispatchWorkgroups(MULTI.size / 8, MULTI.size / 8);
    },

    /** Records every window's sky view, after `airs` changed. */
    record(pass: TgpuComputePass) {
      viewPipeline.with(pass).dispatchWorkgroups(VIEW.width / 8, VIEW.height / 8, WINDOWS);
    },
  };
}
