import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';

/**
 * A small planet's radius in kilometres, with air as deep as the Earth's, so its limb is a tenth
 * of its size: as thick as a spinner's stroke.
 */
export const RADIUS = 600;
/** Where the air ends, in kilometres above the sea. */
const DEPTH = 90;
/** Scattering per kilometre at sea level at an air of 1, and scale heights in kilometres. */
const RAYLEIGH = d.vec3f(5.802e-3, 13.558e-3, 33.1e-3);
const RAYLEIGH_HEIGHT = 8;
const MIE = 3.996e-3;
/** Mie extinction as a multiple of its scattering: haze absorbs a tenth. */
const MIE_LOSS = 1.11;
const MIE_HEIGHT = 1.6;
const MIE_G = 0.78;
/** Ozone's absorption, twice the Earth's: a low sun crosses less air here, and dusk keeps its blue. */
const OZONE = d.vec3f(1.3e-3, 3.762e-3, 0.17e-3);
const OZONE_CENTER = 25;
const OZONE_WIDTH = 15;
/** Radians over which the sun sets, wider than its disc for the light bent around the horizon. */
const SETTING = 0.02;

const TRANSMITTANCE = d.vec2f(256, 96);
const MULTIPLE = 32;
const TRANSMITTANCE_STEPS = 48;
const MULTIPLE_STEPS = 20;
const SPHERE = 8;
const TILE = 8;
/** How steps gather where the air is densest: the power of the distance from there. */
const GATHER = 1.7;

const Air = d.struct({ rayleigh: d.f32, haze: d.f32 });
const Medium = d.struct({ rayleigh: d.vec3f, mie: d.f32, extinction: d.vec3f });
/** Light gathered along a ray, and the share of what lies behind it that comes through. */
export const Sight = d.struct({ light: d.vec3f, through: d.vec3f });
/** A cloud layer met `at` kilometres along a ray, with its light and opacity. */
export const Veil = d.struct({ at: d.f32, light: d.vec3f, opacity: d.f32 });

/** Height above the sea of a point whose origin lies on the sea, precise to millimetres there. */
export const heightOf = (p: d.v3f) => {
  'use gpu';
  const q = std.dot(p, p) + 2 * RADIUS * p.y;
  return q / (std.sqrt(std.max(RADIUS * RADIUS + q, 1)) + RADIUS);
};

/** The unit vector away from the planet's centre. */
export const upAt = (p: d.v3f) => {
  'use gpu';
  return std.normalize(p + d.vec3f(0, RADIUS, 0));
};

/** Near and far distances to the sphere `height` above the sea, the near above the far on a miss. */
export const meet = tgpu.fn(
  [d.vec3f, d.vec3f, d.f32],
  d.vec2f,
)((p, dir, height) => {
  'use gpu';
  const b = std.dot(p, dir) + RADIUS * dir.y;
  const c = std.dot(p, p) + 2 * RADIUS * p.y - height * (2 * RADIUS + height);
  const disc = b * b - c;
  if (disc < 0) {
    return d.vec2f(1, -1);
  }
  // The root that adds magnitudes, then the other from their product, keeps both precise
  const root = std.sqrt(disc);
  if (b > 0) {
    const near = -b - root;
    return d.vec2f(near, c / near);
  }
  const far = -b + root;
  return d.vec2f(c / std.max(far, 1e-9), far);
});

const rayleighPhase = (cosine: number) => {
  'use gpu';
  return (3 / (16 * Math.PI)) * (1 + cosine * cosine);
};

const miePhase = (cosine: number) => {
  'use gpu';
  const g2 = MIE_G * MIE_G;
  return (
    ((3 / (8 * Math.PI)) * ((1 - g2) * (1 + cosine * cosine))) /
    ((2 + g2) * std.pow(1 + g2 - 2 * MIE_G * cosine, 1.5))
  );
};

const reach = Math.sqrt(DEPTH * (2 * RADIUS + DEPTH));

/** Transmittance table coordinates for a height and the cosine of a direction's zenith angle. */
const uvOf = (height: number, mu: number) => {
  'use gpu';
  const r = RADIUS + height;
  const rho = std.sqrt(std.max(height * (2 * RADIUS + height), 0));
  const disc = r * r * (mu * mu - 1) + (RADIUS + DEPTH) * (RADIUS + DEPTH);
  const far = std.max(-r * mu + std.sqrt(std.max(disc, 0)), 0);
  const least = DEPTH - height;
  const uv = d.vec2f((far - least) / (rho + reach - least), rho / reach);
  return (std.saturate(uv) * (TRANSMITTANCE - 1) + 0.5) / TRANSMITTANCE;
};

export type Atmosphere = ReturnType<typeof createAir>;

/**
 * The planet's air: Rayleigh and Mie scattering and ozone in kilometres, with transmittance and
 * multiple scattering in tables after Hillaire (2020), marched per pixel so the limb stays exact.
 * Points are kilometres from a place on the sea, with y up there. Light is per unit of sunlight.
 */
export function createAir(root: TgpuRoot, amounts: d.InferInput<typeof Air>) {
  const air = root.createUniform(Air, amounts);
  const linear = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const table = (width: number, height: number) => {
    const texture = root
      .createTexture({ size: [width, height], format: 'rgba16float' })
      .$usage('sampled', 'storage');
    return {
      into: texture.createView(d.textureStorage2d('rgba16float', 'write-only')),
      view: texture.createView(d.texture2d(d.f32)),
    };
  };
  const passing = table(TRANSMITTANCE.x, TRANSMITTANCE.y);
  const bounced = table(MULTIPLE, MULTIPLE);

  const mediumAt = (height: number) => {
    'use gpu';
    const h = std.max(height, 0);
    const rayleigh = RAYLEIGH * (air.$.rayleigh * std.exp(-h / RAYLEIGH_HEIGHT));
    const mie = MIE * air.$.haze * std.exp(-h / MIE_HEIGHT);
    const ozone =
      OZONE * (air.$.rayleigh * std.saturate(1 - std.abs(h - OZONE_CENTER) / OZONE_WIDTH));
    return Medium({ rayleigh, mie, extinction: rayleigh + mie * MIE_LOSS + ozone });
  };

  /** The share of sunlight that reaches a height where the sun's zenith angle has cosine `mu`. */
  const sunlight = tgpu.fn(
    [d.f32, d.f32],
    d.vec3f,
  )((height, mu) => {
    'use gpu';
    const h = std.clamp(height, 0, DEPTH);
    const r = RADIUS + h;
    const horizon = -std.sqrt(std.max(h * (2 * RADIUS + h), 0)) / r;
    const shown = std.smoothstep(-SETTING, SETTING * 0.5, mu - horizon);
    const passed = std.textureSampleLevel(
      passing.view.$,
      linear.$,
      uvOf(h, std.max(mu, horizon + 0.001)),
      0,
    ).xyz;
    return passed * shown;
  });

  /** Light scattered more than once, arriving evenly from all around. */
  const ambient = tgpu.fn(
    [d.f32, d.f32],
    d.vec3f,
  )((height, mu) => {
    'use gpu';
    // Rows crowd towards the sea, where the haze lies
    const uv = d.vec2f(mu * 0.5 + 0.5, std.sqrt(std.saturate(height / DEPTH)));
    return std.textureSampleLevel(
      bounced.view.$,
      linear.$,
      (uv * (MULTIPLE - 1) + 0.5) / MULTIPLE,
      0,
    ).xyz;
  });

  /**
   * Gathers the air's light from `from` to `to` kilometres along a ray, with a cloud layer in its
   * place between. Steps crowd around the lowest point of the ray, where the air is thickest.
   */
  const along = tgpu.fn(
    [d.vec3f, d.vec3f, d.f32, d.f32, d.vec3f, Veil, d.i32],
    Sight,
  )((eye, dir, from, to, sun, veil, steps) => {
    'use gpu';
    const cosine = std.dot(dir, sun);
    const rayleigh = rayleighPhase(cosine);
    const mie = miePhase(cosine);
    const lowest = std.clamp(-(std.dot(eye, dir) + RADIUS * dir.y), from, to);
    const span = std.max(to - from, 1e-6);
    const part = (lowest - from) / span;
    let light = d.vec3f();
    let through = d.vec3f(1);
    let last = d.f32(from);
    let veiled = false;
    for (let i = d.i32(0); i < steps; i++) {
      const s = (d.f32(i) + 1) / d.f32(steps);
      let t = d.f32(to);
      if (s < part) {
        t = lowest - (lowest - from) * std.pow((part - s) / part, GATHER);
      } else if (part < 1) {
        t = lowest + (to - lowest) * std.pow((s - part) / (1 - part), GATHER);
      }
      if (!veiled && veil.at < t) {
        veiled = true;
        light += through * veil.light * veil.opacity;
        through *= 1 - veil.opacity;
      }
      const step = t - last;
      const p = eye + dir * (last + step * 0.5);
      last = t;
      const height = heightOf(p);
      const mu = std.dot(upAt(p), sun);
      const medium = mediumAt(height);
      const kept = std.exp(medium.extinction * -step);
      const source =
        sunlight(height, mu) * (medium.rayleigh * rayleigh + medium.mie * mie) +
        ambient(height, mu) * (medium.rayleigh + medium.mie);
      light += through * source * ((1 - kept) / std.max(medium.extinction, d.vec3f(1e-8)));
      through *= kept;
    }
    return Sight({ light, through });
  });

  const bakePassing = tgpu.computeFn({
    workgroupSize: [TILE, TILE],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const uv = d.vec2f(gid.xy) / (TRANSMITTANCE - 1);
    const rho = reach * uv.y;
    const r = std.sqrt(rho * rho + RADIUS * RADIUS);
    const least = RADIUS + DEPTH - r;
    const far = least + uv.x * (rho + reach - least);
    let mu = d.f32(1);
    if (far > 0) {
      mu = std.clamp((reach * reach - rho * rho - far * far) / (2 * r * far), -1, 1);
    }
    const dir = d.vec3f(std.sqrt(1 - mu * mu), mu, 0);
    const step = far / TRANSMITTANCE_STEPS;
    let depth = d.vec3f();
    for (let i = 0; i < TRANSMITTANCE_STEPS; i++) {
      const p = d.vec3f(0, r - RADIUS, 0) + dir * ((d.f32(i) + 0.5) * step);
      depth += mediumAt(heightOf(p)).extinction * step;
    }
    std.textureStore(passing.into.$, gid.xy, d.vec4f(std.exp(depth * -1), 1));
  });

  /** Second and higher orders, summed as a geometric series. */
  const bakeBounced = tgpu.computeFn({
    workgroupSize: [TILE, TILE],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const uv = d.vec2f(gid.xy) / (MULTIPLE - 1);
    const mu = uv.x * 2 - 1;
    const sun = d.vec3f(std.sqrt(std.max(1 - mu * mu, 0)), mu, 0);
    const eye = d.vec3f(0, std.max(uv.y * uv.y * DEPTH, 0.01), 0);
    let light = d.vec3f();
    let again = d.vec3f();
    for (let a = 0; a < SPHERE; a++) {
      for (let b = 0; b < SPHERE; b++) {
        const y = 1 - (2 * (d.f32(a) + 0.5)) / SPHERE;
        const phi = (2 * Math.PI * (d.f32(b) + 0.5)) / SPHERE;
        const flat = std.sqrt(1 - y * y);
        const dir = d.vec3f(flat * std.cos(phi), y, flat * std.sin(phi));
        const sea = meet(eye, dir, 0);
        let far = meet(eye, dir, DEPTH).y;
        if (sea.x > 0 && sea.x < sea.y) {
          far = sea.x;
        }
        const step = std.max(far, 0) / MULTIPLE_STEPS;
        let through = d.vec3f(1);
        for (let i = 0; i < MULTIPLE_STEPS; i++) {
          const p = eye + dir * ((d.f32(i) + 0.5) * step);
          const height = heightOf(p);
          const medium = mediumAt(height);
          const kept = std.exp(medium.extinction * -step);
          const share =
            through *
            (medium.rayleigh + medium.mie) *
            ((1 - kept) / std.max(medium.extinction, d.vec3f(1e-8)));
          light += share * sunlight(height, std.dot(upAt(p), sun)) * (1 / (4 * Math.PI));
          again += share;
          through *= kept;
        }
      }
    }
    const samples = SPHERE * SPHERE;
    std.textureStore(
      bounced.into.$,
      gid.xy,
      d.vec4f(light / samples / (d.vec3f(1) - again / samples), 1),
    );
  });

  const passingPipeline = root.createComputePipeline({ compute: bakePassing });
  const bouncedPipeline = root.createComputePipeline({ compute: bakeBounced });

  return {
    along,
    sunlight,
    ambient,
    /** Kilometres along a ray where the air begins and ends, the first above the second on a miss. */
    span: (eye: d.v3f, dir: d.v3f) => {
      'use gpu';
      const ends = meet(eye, dir, DEPTH);
      return d.vec2f(std.max(ends.x, 0), ends.y);
    },
    /** Changes how much there is of the air and its haze. Record `bake` after it. */
    write(next: d.InferInput<typeof Air>) {
      air.write(next);
    },
    /** Records both tables, which last until the air changes. */
    bake(pass: TgpuComputePass) {
      passingPipeline.with(pass).dispatchWorkgroups(TRANSMITTANCE.x / TILE, TRANSMITTANCE.y / TILE);
      bouncedPipeline.with(pass).dispatchWorkgroups(MULTIPLE / TILE, MULTIPLE / TILE);
    },
  };
}
