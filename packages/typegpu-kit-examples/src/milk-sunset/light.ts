// The torch's light in the milk: how much milk lies towards it, and the light that has scattered
// more than once, each of eight wavelengths apart

import { d, std, tgpu, type TgpuComputePass, type TgpuRoot, type TgpuUniform } from 'typegpu';
import {
  centerOf,
  dispatch,
  GRID,
  INNER,
  kernel,
  REACH,
  SEA,
  TOP,
  toWall,
  uvwOf,
  volume,
  type World,
} from './glass.ts';
import type { Milk } from './milk.ts';
import { EYE, GLOBULES, LIQUEUR, MICELLES, VIOLETTE } from './spectrum.ts';

const STEPS = 28;
/** Directions each cell gathers from a frame, and steps along each. */
const RAYS = 6;
const GATHER = 7;
/** Share of the gathered light a step replaces. The rest carries the higher orders. */
const FRESH = 0.09;
/** The torch's strength, for a sky near 1. */
const POWER = 21;
/** Light the glass and the bar return into the drink from its walls. */
const WALLS = 0.1;

const four = (values: readonly number[], first: number) =>
  d.vec4f(values[first]!, values[first + 1]!, values[first + 2]!, values[first + 3]!);
const eye = (channel: number, first: number) =>
  four(
    EYE.map((rgb) => rgb[channel]!),
    first,
  );
const RED = [eye(0, 0), eye(0, 4)] as const;
const GREEN = [eye(1, 0), eye(1, 4)] as const;
const BLUE = [eye(2, 0), eye(2, 4)] as const;
export const FINE = [four(MICELLES, 0), four(MICELLES, 4)] as const;
export const FATTY = [four(GLOBULES, 0), four(GLOBULES, 4)] as const;
export const INKY = [four(LIQUEUR, 0), four(LIQUEUR, 4)] as const;

const TINT = [four(VIOLETTE, 0), four(VIOLETTE, 4)] as const;

/** Eight wavelengths, shortest first. */
export const Bands = d.struct({ low: d.vec4f, high: d.vec4f });

/** Linear sRGB of eight wavelengths' light. */
export const seen = (light: d.Infer<typeof Bands>) => {
  'use gpu';
  return d.vec3f(
    std.dot(light.low, RED[0]) + std.dot(light.high, RED[1]),
    std.dot(light.low, GREEN[0]) + std.dot(light.high, GREEN[1]),
    std.dot(light.low, BLUE[0]) + std.dot(light.high, BLUE[1]),
  );
};

/**
 * What is left of each wavelength behind `milk` of optical depth, `violet` units of violette and
 * `inky` units of liqueur.
 */
export const through = (milk: number, fat: number, violet: number, inky: number) => {
  'use gpu';
  return Bands({
    low: std.exp(-(FINE[0] + FATTY[0] * fat) * milk - TINT[0] * violet - INKY[0] * inky),
    high: std.exp(-(FINE[1] + FATTY[1] * fat) * milk - TINT[1] * violet - INKY[1] * inky),
  });
};

/** Rayleigh's phase function for the fine particles. */
export const rayleigh = (cosine: number) => {
  'use gpu';
  return 0.0597 * (1 + cosine * cosine);
};

/** Mie scattering off the fat, a lobe straight ahead, by Henyey and Greenstein. */
export const mie = (cosine: number) => {
  'use gpu';
  const g = 0.8;
  return (0.0796 * (1 - g * g)) / std.pow(1 + g * g - 2 * g * cosine, 1.5);
};

export function createLight(
  root: TgpuRoot,
  options: {
    readonly world: TgpuUniform<typeof World>;
    readonly milk: Milk;
    /** Distance to whatever stands in the drink and casts a shadow. */
    readonly things: (p: d.v3f) => number;
  },
) {
  const { world, milk, things } = options;
  const beam = volume(root, GRID.beam, 'milk beam');
  const lows = ['a', 'b'].map((name) => volume(root, GRID.glow, `milk glow low ${name}`));
  const highs = ['a', 'b'].map((name) => volume(root, GRID.glow, `milk glow high ${name}`));
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const turn = root.createUniform(d.vec2f);

  const glowLayout = tgpu.bindGroupLayout({
    low: { texture: d.texture3d(d.f32) },
    high: { texture: d.texture3d(d.f32) },
  });
  const intoLayout = tgpu.bindGroupLayout({
    low: { storageTexture: d.textureStorage3d('rgba16float', 'write-only') },
    high: { storageTexture: d.textureStorage3d('rgba16float', 'write-only') },
  });
  const reading = [0, 1].map((i) =>
    root.createBindGroup(glowLayout, { low: lows[i]!.texture, high: highs[i]!.texture }),
  );
  const writing = [0, 1].map((i) =>
    root.createBindGroup(intoLayout, { low: lows[i]!.texture, high: highs[i]!.texture }),
  );
  let current = 0;

  /** The torch's light at a point, before anything is in its way: a soft-edged beam that narrows as
   * the torch is raised, so a high one leaves the liqueur in the dark. */
  const beamAt = (p: d.v3f) => {
    'use gpu';
    const from = p - world.$.torch;
    const away = std.length(from);
    const axis = std.normalize(d.vec3f(-world.$.torch.x, 0, -world.$.torch.z));
    const off = std.acos(std.clamp(std.dot(from, axis) / away, -1, 1));
    const wide = std.mix(d.f32(0.9), 0.56, std.smoothstep(2.15, 2.65, world.$.torch.y));
    const spot =
      0.45 * std.exp(-off * off * 9) + 0.55 * (1 - std.smoothstep(wide * 0.55, wide, off));
    return (POWER * spot * REACH * REACH) / (away * away);
  };

  /** Milk towards the torch as optical depth of green, the light let past it, and the spirit crossed. */
  const towards = (p: d.v3f) => {
    'use gpu';
    return std.textureSampleLevel(beam.read.$, smooth.$, uvwOf(p), 0).xyz;
  };

  /** Each wavelength of the torch's light that reaches a point. */
  const sunAt = (p: d.v3f) => {
    'use gpu';
    const way = towards(p);
    const left = through(way.x, world.$.fat, way.z * world.$.violet, d.f32(0));
    return Bands({ low: left.low * way.y, high: left.high * way.y });
  };

  /** What a second and a third scattering bring from the torch, by its light past less milk. */
  const softAt = (p: d.v3f) => {
    'use gpu';
    const way = towards(p);
    const half = through(way.x * 0.4, world.$.fat, way.z * world.$.violet, d.f32(0));
    const less = through(way.x * 0.12, world.$.fat, way.z * world.$.violet, d.f32(0));
    const strength = way.y * 0.0796;
    return Bands({
      low: (half.low * 0.5 + less.low * 0.25) * strength,
      high: (half.high * 0.5 + less.high * 0.25) * strength,
    });
  };

  /** Light from every side that has already scattered, averaged over direction. */
  const glowAt = (p: d.v3f) => {
    'use gpu';
    const uvw = uvwOf(p);
    return Bands({
      low: std.textureSampleLevel(glowLayout.$.low, smooth.$, uvw, 0),
      high: std.textureSampleLevel(glowLayout.$.high, smooth.$, uvw, 0),
    });
  };

  const shine = kernel(({ id }) => {
    'use gpu';
    const p = centerOf(id, GRID.beam);
    if (std.length(p.xz) > INNER + 0.06) {
      std.textureStore(beam.write.$, id, d.vec4f(0, beamAt(p), 0, 0));
      return;
    }
    const to = world.$.torch - p;
    const dir = std.normalize(to);
    const len = std.max(toWall(p, dir, INNER), 0) / STEPS;
    let depth = d.f32(0);
    let inky = d.f32(0);
    let spirit = d.f32(0);
    let open = d.f32(1);
    for (let i = 0; i < STEPS; i++) {
      const q = p + dir * ((d.f32(i) + 0.5) * len);
      if (q.y < SEA) {
        inky += len;
      } else if (q.y < TOP) {
        depth += milk.at(q) * len;
        spirit += len;
      }
      open = std.min(open, std.saturate(0.5 + things(q) * 22));
    }
    std.textureStore(
      beam.write.$,
      id,
      d.vec4f(depth, beamAt(p) * open * std.exp(-inky * 5), spirit, 0),
    );
  });

  /** Gathers what the milk round a cell scatters its way, one more order every time. */
  const gather = kernel(({ id }) => {
    'use gpu';
    const p = centerOf(id, GRID.glow);
    const radius = std.length(p.xz);
    // Cells outside hold what the wall beside them does, for the filter to read
    const start = d.vec3f(p.x, p.y, p.z);
    const pull = std.min(1, (INNER - 0.02) / std.max(radius, 1e-3));
    start.x *= pull;
    start.z *= pull;

    let low = d.vec4f();
    let high = d.vec4f();
    for (let k = 0; k < RAYS; k++) {
      const u = std.fract((d.f32(k) + 0.5) / RAYS + turn.$.x * 0.381966);
      const angle = 6.28318 * std.fract(d.f32(k) * 0.618034 + turn.$.x * 0.754878);
      const y = u * 2 - 1;
      const across = std.sqrt(std.max(1 - y * y, 0));
      const dir = d.vec3f(across * std.cos(angle), y, across * std.sin(angle));
      const len = std.min(toWall(start, dir, INNER), 2.2) / GATHER;
      let passed = Bands({ low: d.vec4f(1), high: d.vec4f(1) });
      for (let i = 0; i < GATHER; i++) {
        const q = start + dir * ((d.f32(i) + 0.5) * len);
        // The surfaces above and below mirror what passes them
        q.y = SEA + std.abs(q.y - SEA);
        q.y = TOP - std.abs(TOP - q.y);
        const density = milk.at(q);
        const sun = sunAt(q);
        const glow = glowAt(q);
        const step = through(density * len, world.$.fat, world.$.violet * len, d.f32(0));
        // Of the light a step stops, the milk scatters its share and the violette keeps the rest
        const milkLow = (FINE[0] + FATTY[0] * world.$.fat) * density;
        const milkHigh = (FINE[1] + FATTY[1] * world.$.fat) * density;
        const shareLow = milkLow / (milkLow + TINT[0] * world.$.violet + 1e-4);
        const shareHigh = milkHigh / (milkHigh + TINT[1] * world.$.violet + 1e-4);
        low += passed.low * (1 - step.low) * shareLow * (sun.low * 0.0796 + glow.low);
        high += passed.high * (1 - step.high) * shareHigh * (sun.high * 0.0796 + glow.high);
        passed = Bands({ low: passed.low * step.low, high: passed.high * step.high });
      }
      const wall = glowAt(start + dir * (len * GATHER * 0.96));
      low += passed.low * wall.low * WALLS;
      high += passed.high * wall.high * WALLS;
    }
    const before = glowAt(p);
    std.textureStore(intoLayout.$.low, id, std.mix(before.low, low / RAYS, turn.$.y));
    std.textureStore(intoLayout.$.high, id, std.mix(before.high, high / RAYS, turn.$.y));
  });

  const shining = root.createComputePipeline({ compute: shine });
  const gathering = root.createComputePipeline({ compute: gather });
  const shines = milk.groups.map((group) => shining.with(group));
  const gathers = milk.groups.map((group) =>
    [0, 1].map((i) =>
      gathering
        .with(group)
        .with(reading[i]!)
        .with(writing[1 - i]!),
    ),
  );
  let turned = 0;

  return {
    beamAt,
    towards,
    sunAt,
    softAt,
    glowAt,
    layout: glowLayout,
    /** Binds the scattered light `glowAt` reads. */
    get group() {
      return reading[current]!;
    },
    /** Lights the milk after `steps` steps of its flow. */
    record(pass: TgpuComputePass, steps: number) {
      turned = (turned + 1) % 4096;
      turn.write(d.vec2f(turned, 1 - (1 - FRESH) ** steps));
      pass.setPipeline(shines[milk.current]!);
      dispatch(pass, GRID.beam);
      pass.setPipeline(gathers[milk.current]![current]!);
      dispatch(pass, GRID.glow);
      current = 1 - current;
    },
  };
}
export type Light = ReturnType<typeof createLight>;
