import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';

// The air in kilometres and per kilometre: transmittance, multiple scattering and a sky view
// baked into tables, after Hillaire's 2020 sky, with dust, ozone and the eye's height free to turn

const PI = Math.PI;
const EARTH = 6360;
const TOP = 6460;
/** From the ground's horizon to the top of the air. */
const RIM = Math.sqrt(TOP * TOP - EARTH * EARTH);
const RAYLEIGH = d.vec3f(5.802e-3, 13.558e-3, 33.1e-3);
/** Mie scattering at a dust of 1. It takes more of the blue, as desert dust does. */
const DUST = d.vec3f(3.996e-3, 3.72e-3, 3.2e-3);
const DUST_TAKEN = d.vec3f(4.44e-3, 4.5e-3, 4.75e-3);
/** Absorption by a layer of 300 Dobson units. */
const OZONE = d.vec3f(0.65e-3, 1.881e-3, 0.085e-3);
const LOBE = 0.78;
/** The sea's share of light sent back up. */
const GROUND = d.vec3f(0.03, 0.045, 0.06);

const THROUGH = [256, 64] as const;
const AGAIN = [32, 32] as const;
const VIEW = [192, 160] as const;
const FORMAT = 'rgba16float';
/** Directions a multiple-scattering texel gathers from, on a side, and steps along each. */
const AROUND = 8;
const AGAIN_STEPS = 20;
const VIEW_STEPS = 32;

export const Air = d.struct({
  /** Times the aerosol of a clear day. */
  dust: d.f32,
  /** Times 300 Dobson units. */
  ozone: d.f32,
  /** The eye above the sea, in kilometres. */
  height: d.f32,
  /** The sun's angle over the level, in radians. */
  sun: d.f32,
});

const Medium = d.struct({ air: d.vec3f, dust: d.vec3f, taken: d.vec3f });

const mediumAt = (h: number, dust: number, ozone: number) => {
  'use gpu';
  const air = RAYLEIGH * std.exp(-h / 8);
  const grains = std.exp(-h / 1.2) * dust;
  const layer = std.max(1 - std.abs(h - 25) / 15, 0) * ozone;
  return Medium({
    air,
    dust: DUST * grains,
    taken: air + DUST_TAKEN * grains + OZONE * layer,
  });
};

const toTop = (r: number, mu: number) => {
  'use gpu';
  return -r * mu + std.sqrt(std.max(r * r * (mu * mu - 1) + TOP * TOP, 0));
};

const toGround = (r: number, mu: number) => {
  'use gpu';
  const disc = r * r * (mu * mu - 1) + EARTH * EARTH;
  if (mu >= 0 || disc < 0) {
    return d.f32(-1);
  }
  return -r * mu - std.sqrt(disc);
};

/** How far under the level the horizon lies from `h` kilometres up, in radians. */
export const dipOf = (h: number) => {
  'use gpu';
  return std.acos(std.clamp(EARTH / (EARTH + h), 0, 1));
};

const airPhase = (mu: number) => {
  'use gpu';
  return (3 / (16 * PI)) * (1 + mu * mu);
};

const dustPhase = (mu: number) => {
  'use gpu';
  const g2 = LOBE * LOBE;
  const under = (2 + g2) * std.pow(std.max(1 + g2 - 2 * LOBE * mu, 1e-4), 1.5);
  return ((3 / (8 * PI)) * ((1 - g2) * (1 + mu * mu))) / under;
};

/** Marches the share of sunlight left at radius `r`, for air no table holds. */
const marched = (r: number, mu: number, steps: number, dust: number, ozone: number) => {
  'use gpu';
  const step = toTop(r, mu) / steps;
  let depth = d.vec3f();
  for (let i = 0; d.f32(i) < steps; i++) {
    const t = (d.f32(i) + 0.5) * step;
    const h = std.sqrt(r * r + t * t + 2 * r * mu * t) - EARTH;
    depth += mediumAt(std.max(h, 0), dust, ozone).taken * step;
  }
  return std.exp(depth * -1);
};

/** How much of the sun's disc stands clear of the ground at `r`. */
const clear = (r: number, mu: number) => {
  'use gpu';
  const horizon = -std.sqrt(std.max(1 - (EARTH / r) * (EARTH / r), 0));
  return std.smoothstep(-0.0065, 0.0045, mu - horizon);
};

const kernel = tgpu.computeFn({
  workgroupSize: [8, 8],
  in: { gid: d.builtin.globalInvocationId },
});

/** Creates the air: its tables, and the sky and sunlight read from them. */
export function createAir(root: TgpuRoot, start: d.InferInput<typeof Air>) {
  const air = root.createUniform(Air, start);
  const table = ([width, height]: readonly [number, number]) =>
    root.createTexture({ size: [width, height], format: FORMAT }).$usage('sampled', 'storage');
  const linear = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const written = d.textureStorage2d(FORMAT);

  const throughTable = table(THROUGH);
  const againTable = table(AGAIN);
  const skyTable = table(VIEW);
  const dustTable = table(VIEW);
  const throughOut = throughTable.createView(written);
  const againOut = againTable.createView(written);
  const skyOut = skyTable.createView(written);
  const dustOut = dustTable.createView(written);
  const throughIn = throughTable.createView();
  const againIn = againTable.createView();
  const skyIn = skyTable.createView();
  const dustIn = dustTable.createView();

  const bakeThrough = kernel(({ gid }) => {
    'use gpu';
    if (gid.x >= THROUGH[0] || gid.y >= THROUGH[1]) {
      return;
    }
    const at = d.vec2f(gid.xy) / d.vec2f(THROUGH[0] - 1, THROUGH[1] - 1);
    // Bruneton's spacing: fine near the ground and the horizon
    const level = RIM * at.y;
    const r = std.sqrt(level * level + EARTH * EARTH);
    const near = TOP - r;
    const length = near + at.x * (level + RIM - near);
    let mu = d.f32(1);
    if (length > 0) {
      mu = (RIM * RIM - level * level - length * length) / (2 * r * length);
    }
    const share = marched(r, std.clamp(mu, -1, 1), d.f32(40), air.$.dust, air.$.ozone);
    std.textureStore(throughOut.$, gid.xy, d.vec4f(share, 1));
  });

  /** The share of light left between radius `r` and the top of the air, along cosine `mu`. */
  const through = (r: number, mu: number) => {
    'use gpu';
    const level = std.sqrt(std.max(r * r - EARTH * EARTH, 0));
    const near = TOP - r;
    const at = d.vec2f((toTop(r, mu) - near) / std.max(level + RIM - near, 1e-3), level / RIM);
    const size = d.vec2f(THROUGH[0], THROUGH[1]);
    const uv = (std.saturate(at) * (size - 1) + 0.5) / size;
    return std.textureSampleLevel(throughIn.$, linear.$, uv, 0).xyz;
  };

  /** Sunlight at radius `r`, for a sun of 1 above the air. */
  const sunlight = (r: number, mu: number) => {
    'use gpu';
    return through(r, mu) * clear(r, mu);
  };

  const again = (h: number, mu: number) => {
    'use gpu';
    const size = d.vec2f(AGAIN[0], AGAIN[1]);
    const at = d.vec2f(mu * 0.5 + 0.5, std.sqrt(std.saturate(h / (TOP - EARTH))));
    return std.textureSampleLevel(againIn.$, linear.$, (at * (size - 1) + 0.5) / size, 0).xyz;
  };

  const bakeAgain = kernel(({ gid }) => {
    'use gpu';
    if (gid.x >= AGAIN[0] || gid.y >= AGAIN[1]) {
      return;
    }
    const at = d.vec2f(gid.xy) / d.vec2f(AGAIN[0] - 1, AGAIN[1] - 1);
    const mu = at.x * 2 - 1;
    const sun = d.vec3f(std.sqrt(std.max(1 - mu * mu, 0)), mu, 0);
    const r = EARTH + 0.01 + at.y * at.y * (TOP - EARTH - 0.02);
    let second = d.vec3f();
    let kept = d.vec3f();
    for (let j = 0; j < AROUND * AROUND; j++) {
      const y = 1 - (2 * (std.floor(d.f32(j) / AROUND) + 0.5)) / AROUND;
      const turn = ((d.f32(j % AROUND) + 0.5) / AROUND) * 2 * PI;
      const flat = std.sqrt(1 - y * y);
      const way = d.vec3f(std.cos(turn) * flat, y, std.sin(turn) * flat);
      const hit = toGround(r, y);
      const length = std.select(toTop(r, y), hit, hit >= 0);
      const step = length / AGAIN_STEPS;
      let left = d.vec3f(1);
      for (let i = 0; i < AGAIN_STEPS; i++) {
        const position = d.vec3f(0, r, 0) + way * ((d.f32(i) + 0.5) * step);
        const radius = std.length(position);
        const here = mediumAt(std.max(radius - EARTH, 0), air.$.dust, air.$.ozone);
        const scattered = here.air + here.dust;
        const lost = std.exp(here.taken * -step);
        const gained = (left - left * lost) / std.max(here.taken, d.vec3f(1e-7));
        const lit = sunlight(radius, std.dot(position, sun) / radius);
        second += (scattered * lit * gained) / (4 * PI);
        kept += scattered * gained;
        left *= lost;
      }
      if (hit >= 0) {
        second += (left * GROUND * sunlight(EARTH + 0.01, mu) * std.max(mu, 0)) / PI;
      }
    }
    const count = AROUND * AROUND;
    const all = second / count / (1 - std.min(kept / count, d.vec3f(0.96)));
    std.textureStore(againOut.$, gid.xy, d.vec4f(all, 1));
  });

  const bakeSky = kernel(({ gid }) => {
    'use gpu';
    if (gid.x >= VIEW[0] || gid.y >= VIEW[1]) {
      return;
    }
    const at = d.vec2f(gid.xy) / d.vec2f(VIEW[0] - 1, VIEW[1] - 1);
    const away = at.x * at.x * PI;
    const dip = dipOf(air.$.height);
    const v = at.y * 2 - 1;
    // The two middle rows lie on either side of the horizon, finest there
    const range = std.select(PI / 2 + dip, PI / 2 - dip, v > 0);
    const tilt = std.sign(v) * -1 * v * v * range - dip;
    const way = d.vec3f(
      std.sin(away) * std.cos(tilt),
      std.sin(tilt),
      std.cos(away) * std.cos(tilt),
    );
    const sun = d.vec3f(0, std.sin(air.$.sun), std.cos(air.$.sun));
    const r = EARTH + air.$.height;
    const hit = toGround(r, way.y);
    const below = v > 0;
    const grazing = std.sqrt(std.max(r * r - EARTH * EARTH, 0));
    const length = std.select(toTop(r, way.y), std.select(grazing, hit, hit >= 0), below);
    const mu = std.dot(way, sun);

    let light = d.vec3f();
    let grains = d.vec3f();
    let left = d.vec3f(1);
    for (let i = 0; i < VIEW_STEPS; i++) {
      const near = d.f32(i) / VIEW_STEPS;
      const far = d.f32(i + 1) / VIEW_STEPS;
      const step = length * (far * far - near * near);
      const position = d.vec3f(0, r, 0) + way * (length * (near + far) * (near + far) * 0.25);
      const radius = std.length(position);
      const h = std.max(radius - EARTH, 0);
      const here = mediumAt(h, air.$.dust, air.$.ozone);
      const lost = std.exp(here.taken * -step);
      const gained = (left - left * lost) / std.max(here.taken, d.vec3f(1e-7));
      const up = std.dot(position, sun) / radius;
      const lit = sunlight(radius, up);
      light += (here.air * lit * airPhase(mu) + (here.air + here.dust) * again(h, up)) * gained;
      grains += here.dust * lit * gained;
      left *= lost;
    }
    if (below) {
      light += (left * GROUND * sunlight(EARTH + 0.01, sun.y) * std.max(sun.y, 0)) / PI;
    }
    std.textureStore(skyOut.$, gid.xy, d.vec4f(light, 1));
    std.textureStore(dustOut.$, gid.xy, d.vec4f(grains, 1));
  });

  const throughPipeline = root.createComputePipeline({ compute: bakeThrough });
  const againPipeline = root.createComputePipeline({ compute: bakeAgain });
  const skyPipeline = root.createComputePipeline({ compute: bakeSky });

  /** The sky `away` radians of compass from the sun and `rise` radians over the horizon. */
  const sky = (away: number, rise: number) => {
    'use gpu';
    const dip = dipOf(air.$.height);
    const range = std.select(PI / 2 + dip, PI / 2 - dip, rise < 0);
    const v = std.sqrt(std.saturate(std.abs(rise) / range));
    const size = d.vec2f(VIEW[0], VIEW[1]);
    const row = std.select(
      std.min((0.5 - v * 0.5) * (size.y - 1), size.y / 2 - 1),
      std.max((0.5 + v * 0.5) * (size.y - 1), size.y / 2),
      rise < 0,
    );
    const turn = std.acos(std.clamp(std.cos(away), -1, 1));
    const uv = (d.vec2f(std.sqrt(turn / PI) * (size.x - 1), row) + 0.5) / size;
    const tilt = rise - dip;
    // The dust's bright lobe is too narrow for the table, so it goes on here
    const mu =
      std.sin(tilt) * std.sin(air.$.sun) + std.cos(tilt) * std.cos(air.$.sun) * std.cos(turn);
    const light = std.textureSampleLevel(skyIn.$, linear.$, uv, 0).xyz;
    return light + std.textureSampleLevel(dustIn.$, linear.$, uv, 0).xyz * dustPhase(mu);
  };

  /**
   * The same light marched for air with another dust, ozone or height, near enough for a strip: the
   * light scattered twice and the sun's height are still this air's.
   */
  const preview = (away: number, rise: number, dust: number, ozone: number, height: number) => {
    'use gpu';
    const tilt = std.max(rise, 0.002) - dipOf(height);
    const way = d.vec3f(
      std.sin(away) * std.cos(tilt),
      std.sin(tilt),
      std.cos(away) * std.cos(tilt),
    );
    const sun = d.vec3f(0, std.sin(air.$.sun), std.cos(air.$.sun));
    const r = EARTH + height;
    const length = toTop(r, way.y);
    const mu = std.dot(way, sun);
    let light = d.vec3f();
    let left = d.vec3f(1);
    for (let i = 0; i < 14; i++) {
      const near = d.f32(i) / 14;
      const far = d.f32(i + 1) / 14;
      const step = length * (far * far - near * near);
      const position = d.vec3f(0, r, 0) + way * (length * (near + far) * (near + far) * 0.25);
      const radius = std.length(position);
      const h = std.max(radius - EARTH, 0);
      const here = mediumAt(h, dust, ozone);
      const up = std.dot(position, sun) / radius;
      const lit = marched(radius, up, d.f32(8), dust, ozone) * clear(radius, up);
      const added = here.air * lit * airPhase(mu) + here.dust * lit * dustPhase(mu);
      const lost = std.exp(here.taken * -step);
      const gained = (left - left * lost) / std.max(here.taken, d.vec3f(1e-7));
      light += (added + (here.air + here.dust) * again(h, up)) * gained;
      left *= lost;
    }
    return light;
  };

  /** The sun's light as the eye sees it, before the ground cuts it off. */
  const sunSeen = () => {
    'use gpu';
    const r = EARTH + air.$.height;
    const level = -std.sin(dipOf(air.$.height));
    return through(r, std.max(std.sin(air.$.sun), level + 0.004));
  };

  let stale = true;
  let moved = true;
  let now: d.InferInput<typeof Air> = start;
  return {
    air,
    sky,
    preview,
    sunSeen,
    /** Changes the air or its sun, and which tables the next `bake` renews. */
    set(wanted: d.InferInput<typeof Air>) {
      // As the GPU holds them, so that a value which has settled there bakes nothing
      const next = {
        dust: Math.fround(wanted.dust),
        ozone: Math.fround(wanted.ozone),
        height: Math.fround(wanted.height),
        sun: Math.fround(wanted.sun),
      };
      const thicker = next.dust !== now.dust || next.ozone !== now.ozone;
      if (!thicker && next.sun === now.sun && next.height === now.height) return;
      stale ||= thicker;
      moved = true;
      now = next;
      air.write(next);
    },
    /** Bakes the tables this frame's sky needs. */
    bake(pass: TgpuComputePass) {
      if (stale) {
        throughPipeline.with(pass).dispatchWorkgroups(THROUGH[0] / 8, THROUGH[1] / 8);
        againPipeline.with(pass).dispatchWorkgroups(AGAIN[0] / 8, AGAIN[1] / 8);
        stale = false;
      }
      if (!moved) return;
      moved = false;
      skyPipeline.with(pass).dispatchWorkgroups(VIEW[0] / 8, VIEW[1] / 8);
    },
  };
}

export type AirTables = ReturnType<typeof createAir>;
