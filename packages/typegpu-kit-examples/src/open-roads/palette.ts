// Procedural materials: ground biomes, crops, cliff strata, snow, animated water/ice and cards

import { hexToRgb, srgbToLinear } from '@typegpu/color';
import { materials, shading } from '@typegpu/kit';
import { perlin2d, randf } from '@typegpu/noise';
import { d, std, tgpu } from 'typegpu';
import { GRASS_SWATCH, PAINTED, ROAD_SWATCH, TINTED, WATER_SWATCH } from './paint.ts';

export const time = tgpu.accessor(d.f32);
export const dusk = tgpu.accessor(d.f32);
export const shade = tgpu.accessor(d.f32);
export const lamplight = tgpu.slot<(world: d.v3f) => d.v3f>();

export const lit = (color: d.v3f, rough: number, world: d.v3f, normal: d.v3f, near: number) => {
  'use gpu';
  return (
    shading.shade(materials.glossy(color, rough), shading.pointAt(world, normal)) +
    color * lamplight.$(world) * near
  );
};

const lin = (code: string) => srgbToLinear(hexToRgb(code));
/** Compile-time sRGB hex to linear vec3f for shaders. */
export const hex = tgpu.comptime((s: string) => srgbToLinear(hexToRgb(s)));

const SWATCH_HEX: Record<number, readonly [string, number?]> = {
  0: ['#9c7350'],
  4: ['#d8cab4'],
  5: ['#efeff2'],
  8: ['#e2c68c'],
  10: ['#f0eee6'],
  [ROAD_SWATCH]: ['#3d4356', 0.7],
};
export const SWATCHES = tgpu.const(
  d.arrayOf(d.vec4f, 16),
  Array.from({ length: 16 }, (_, i) => {
    const [code, r = 0.85] = SWATCH_HEX[i] ?? ['#9a9aa2'];
    return d.vec4f(lin(code), r);
  }),
);

/** A vertex's linear colour and roughness. Grass/leaves and tinted faces take `tint`. */
export const paintedWith = (paint: number, tint: d.v3f) => {
  'use gpu';
  const low = paint & 255;
  if (low < PAINTED) return std.select(SWATCHES.$[low], d.vec4f(tint, 0.9), low === GRASS_SWATCH);
  const rgb = srgbToLinear(std.unpack4x8unorm(paint).yzw);
  return d.vec4f(rgb * std.select(d.vec3f(1), tint, low === TINTED), 0.75);
};

const CROP_HEX = ['#dcb552', '#6ea24a', '#9a7fc4', '#e6cf3e', '#8d6544'];
const CROP = tgpu.const(d.arrayOf(d.vec3f, CROP_HEX.length + 1), [d.vec3f(), ...CROP_HEX.map(lin)]);

/** Deterministic crop plot index (0..5) and furrow orientation (0..1) for a cell. */
export const cropAt = (cell: d.v2i) => {
  'use gpu';
  const strip = std.floor(d.f32(cell.y) / 3);
  randf.seed2(d.vec2f(strip, 7.7));
  randf.seed2(d.vec2f(std.floor(d.f32(cell.x) / 5 + randf.sample()), strip) + 0.37);
  return d.vec2f(std.floor(randf.sample() * (CROP_HEX.length + 0.99)), randf.sample());
};

/** Ground albedo from world position, filter width, uprightness, `(warmth, above, farm)` and cell. */
export const groundAt = (
  world: d.v3f,
  wide: d.v2f,
  upright: number,
  info: d.v3f,
  cellPos: d.v2f,
) => {
  'use gpu';
  const broad = perlin2d.sample(world.xz * 0.11 + 5.3);
  const fine = perlin2d.sample(world.xz * 0.63 + 17.9);
  const grain = perlin2d.sample(world.xz * 3.1 + 7.7) * std.saturate(1.3 - std.length(wide) * 5);
  const warm = info.x + fine * 0.12 + broad * 0.15;
  let color = std.mix(hex('#86a84e'), hex('#5f8a3f'), std.saturate(broad * 1.3 + 0.5));
  color = std.mix(color, hex('#c2ab5c'), std.smoothstep(0.12, 0.5, warm));
  color = std.mix(color, hex('#dfb878'), std.smoothstep(0.45, 0.8, warm));
  color = std.mix(color, hex('#98a07a'), std.smoothstep(-0.12, -0.4, warm));
  if (info.z > 0) {
    const plot = cropAt(d.vec2i(std.floor(cellPos)));
    if (plot.x > 0) {
      const along = plot.y > 0.5;
      const sharp = std.saturate(1.4 - std.select(wide.y, wide.x, along) * 10);
      const furrow = std.sin(std.select(world.z, world.x, along) * (Math.PI * 10)) * sharp;
      color = std.mix(color, CROP.$[d.u32(plot.x)] * (0.84 - furrow * 0.21), info.z);
    }
  }
  color *= 1 + fine * 0.14 + std.clamp(grain, -0.1, 0.1) * 0.5;
  color = std.mix(color, hex('#e3cf9f'), std.smoothstep(0.2, 0.06, info.y + fine * 0.05));
  const slope = upright + fine * 0.09 + grain * 0.06;
  const layer = std.fract(world.y * 1.15 + broad * 1.4 + fine * 0.35);
  const bands = std.smoothstep(0.1, 0.18, layer) - std.smoothstep(0.55, 0.62, layer) * 0.6;
  const stone =
    std.mix(hex('#8b8880'), hex('#b0714a'), std.smoothstep(0, 0.5, warm)) * (0.82 + bands * 0.3);
  color = std.mix(color, stone, std.smoothstep(0.82, 0.77, slope));
  const cold = std.max((-0.46 - warm) * 5, (world.y - 6 - warm * 3.4 - fine * 0.7) * 1.1);
  const snow = std.smoothstep(0.4, 0.58, std.saturate(cold) + grain * 0.35 + fine * 0.12);
  const holds = std.smoothstep(0.7, 0.74, slope) * std.smoothstep(0, 0.12, info.y);
  return std.mix(color, d.vec3f(0.88, 0.91, 0.96), snow * holds);
};

export const RIVER_DEPTH = 0.35;

export const waterLit = (
  world: d.v3f,
  surface: d.v3f,
  depth: number,
  out: number,
  warmth: number,
) => {
  'use gpu';
  const at = world.xz * 2.3;
  const drift = time.$ * 0.5;
  const tilt = d.vec2f(
    perlin2d.sample(at + d.vec2f(drift, 0)),
    perlin2d.sample(at.yx + d.vec2f(7.3, drift)),
  );
  let rapid = d.f32(0);
  const slopeLen = std.length(surface.xz);
  if (slopeLen > 0.04) {
    const dn = surface.xz / slopeLen;
    const uv = d.vec2f(
      std.dot(world.xz, dn) * 2.2 - time.$ * 2.4,
      std.dot(world.xz, d.vec2f(-dn.y, dn.x)) * 9,
    );
    rapid = std.saturate((1 - surface.y) * 3.2) * std.smoothstep(-0.25, 0.3, perlin2d.sample(uv));
  }
  const shore = std.smoothstep(
    0.22,
    0.12,
    out + tilt.y * 0.22 + std.sin(time.$ * 1.1 + tilt.x * 5) * 0.04,
  );
  const floes =
    perlin2d.sample(world.xz * 0.45 + 31.7) * 0.2 + perlin2d.sample(world.xz * 1.7) * 0.05;
  const frozen = std.smoothstep(0.012, -0.012, warmth + 0.62 + floes);
  let color = std.mix(hex('#6fc3bf'), hex('#14507c'), 1 - std.exp(-depth * 1.5));
  color = std.mix(color, hex('#f4fbff'), std.max(rapid * 0.85, shore * 0.7));
  color = std.mix(color, hex('#cfe6f2') * (1 + tilt.y * 0.25), frozen) * (1 - dusk.$ * 0.5);
  const rough = std.mix(0.12, 0.6, std.max(rapid, std.max(frozen * 0.5, shore)));
  const normal = std.normalize(surface + d.vec3f(tilt.x, 0, tilt.y) * (0.09 * (1 - frozen)));
  const light = lit(color, rough, world, normal, 0.5);
  const peak = std.max(light.x, std.max(light.y, light.z));
  const from = 0.7 - dusk.$ * 0.56;
  const over = std.max(peak - from, 0);
  const kept = from + over / (1 + over / (0.75 - dusk.$ * 0.525));
  return ((light * kept) / std.max(peak, from)) * shade.$;
};

export const KIND = { ground: 0, road: 1, river: 2, other: 3, back: 4 };
export const UNDERSIDE = 255;
export const BORDER = 0.05;
export const RIM = d.vec3f(1.3, 0.8, 0.17);
export const INK = tgpu.const(
  d.arrayOf(d.vec3f, 5),
  ['#9dbb62', '#6f7286', '#62b4cf', '#f7efdf', '#e6d5b4'].map(lin),
);
export const SHINE = tgpu.const(d.arrayOf(d.vec3f, 5), [
  d.vec3f(),
  d.vec3f(0.62, 0.25, 0.05),
  d.vec3f(0.035, 0.29, 0.56),
  d.vec3f(),
  d.vec3f(),
]);

export const kindOf = (paint: number) => {
  'use gpu';
  if (paint === UNDERSIDE) return d.u32(KIND.back);
  if (paint === GRASS_SWATCH) return d.u32(KIND.ground);
  if (paint === WATER_SWATCH) return d.u32(KIND.river);
  return std.select(d.u32(KIND.other), KIND.road, (paint & 15) === ROAD_SWATCH);
};

export const faceOf = (kind: number, share: d.v2f, ground: d.v3f) => {
  'use gpu';
  const rim = 0.5 - std.max(std.abs(share.x - 0.5), std.abs(share.y - 0.5));
  const inside = std.mix(hex('#f7efdf'), ground, std.smoothstep(BORDER * 0.7, BORDER, rim));
  return d.vec4f(std.select(INK.$[kind], inside, kind === KIND.ground), rim);
};
