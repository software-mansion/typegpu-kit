// What everything is made of. The ground has no texture: its colour follows from its climate, its
// height, its slope and how near water lies, so painting the land changes it as it rises

import { materials, shading } from '@typegpu/kit';
import { hexToRgb, srgbToLinear } from '@typegpu/color';
import { perlin2d } from '@typegpu/noise';
import { d, std, tgpu } from 'typegpu';
import { GRASS_SWATCH, ROAD_SWATCH, WATER_SWATCH, colorOf, isSwatch, isTinted } from './paint.ts';

/** Seconds, for the water and the clouds. */
export const time = tgpu.accessor(d.f32);
/** From 0 by day to 1 at night. */
export const dusk = tgpu.accessor(d.f32);
/** What the shade over the land leaves of the light while you choose a tile, or 1. */
export const shade = tgpu.accessor(d.f32);
/** The light of lamps and cars over a point of the world. */
export const lamplight = tgpu.slot<(world: d.v3f) => d.v3f>();

/** The light from a surface: the sun's and the sky's, and what lamps `near` it add. */
export const lit = (color: d.v3f, roughness: number, world: d.v3f, normal: d.v3f, near: number) => {
  'use gpu';
  const light = shading.shade(materials.glossy(color, roughness), shading.pointAt(world, normal));
  return light + color * lamplight.$(world) * near;
};

const linear = (hex: string) => srgbToLinear(hexToRgb(hex));
/** Compile-time sRGB hex to linear vec3f for shaders. */
export const hex = tgpu.comptime((s: string) => srgbToLinear(hexToRgb(s)));

/** Colour and roughness by swatch, in the order of the kit's texture. Those no model uses are grey. */
const COLORS: Readonly<Record<number, readonly [hex: string, roughness?: number]>> = {
  0: ['#9c7350'], // paths, trunks and rocks
  4: ['#d8cab4'], // kerbs
  5: ['#efeff2'],
  8: ['#e2c68c'], // sand
  10: ['#f0eee6'], // road markings
  [ROAD_SWATCH]: ['#3d4356', 0.7],
};
export const SWATCHES = tgpu.const(
  d.arrayOf(d.vec4f, 16),
  Array.from({ length: 16 }, (_, column) => {
    const [code, roughness = 0.85] = COLORS[column] ?? ['#9a9aa2'];
    return d.vec4f(linear(code), roughness);
  }),
);

/** A vertex's colour and roughness. Leaves take the tint. */
export const paintedWith = (paint: number, tint: d.v3f) => {
  'use gpu';
  if (isSwatch(paint)) {
    return std.select(SWATCHES.$[paint & 15], d.vec4f(tint, 0.9), (paint & 15) === GRASS_SWATCH);
  }
  return d.vec4f(
    srgbToLinear(colorOf(paint)) * std.select(d.vec3f(1), tint, isTinted(paint)),
    0.75,
  );
};

const MEADOW = linear('#86a84e');
const MOSS = linear('#5f8a3f');
const STRAW = linear('#c2ab5c');
const DUNE = linear('#dfb878');
const TUNDRA = linear('#98a07a');
const BEACH = linear('#e3cf9f');
const ROCK = linear('#8b8880');
const RUST = linear('#b0714a');

/** Crops by number from 1: wheat, greens, lavender, rape and ploughed earth. */
export const CROPS = 5;
const CROP = tgpu.const(d.arrayOf(d.vec3f, CROPS + 1), [
  d.vec3f(),
  ...['#dcb552', '#6ea24a', '#9a7fc4', '#e6cf3e', '#8d6544'].map(linear),
]);

/**
 * Open ground: `wide` is how much of it a pixel spans, `above` how far it lies over the water nearby
 * and `upright` how much its slope faces up, from 0 to 1. `crop` is a field's crop, whether its rows
 * run along x and how far it has grown.
 */
export const groundAt = (
  world: d.v3f,
  wide: d.v2f,
  upright: number,
  warmth: number,
  above: number,
  crop: d.v3f,
) => {
  'use gpu';
  const broad = perlin2d.sample(world.xz * 0.11 + 5.3);
  const fine = perlin2d.sample(world.xz * 0.63 + 17.9);
  // A grain that goes before it is finer than pixels
  const grain = perlin2d.sample(world.xz * 3.1 + 7.7) * std.saturate(1.3 - std.length(wide) * 5);
  const warm = warmth + fine * 0.12 + broad * 0.15;
  let color = std.mix(MEADOW, MOSS, std.saturate(broad * 1.3 + 0.5));
  color = std.mix(color, STRAW, std.smoothstep(0.12, 0.5, warm));
  color = std.mix(color, DUNE, std.smoothstep(0.45, 0.8, warm));
  color = std.mix(color, TUNDRA, std.smoothstep(-0.12, -0.4, warm));

  // Five rows to a tile, which melt into one colour once they are finer than pixels
  const along = crop.y > 0.5;
  const sharp = std.saturate(1.4 - std.select(wide.y, wide.x, along) * 10);
  const furrow = std.sin(std.select(world.z, world.x, along) * Math.PI * 10) * sharp;
  color = std.mix(color, CROP.$[d.u32(crop.x)] * (0.84 - furrow * 0.21), crop.z);
  color *= 1 + fine * 0.14 + std.clamp(grain, -0.1, 0.1) * 0.5;
  color = std.mix(color, BEACH, std.smoothstep(0.2, 0.06, above + fine * 0.05));

  // Rock in bands where it is too steep for soil, and snow where it is cold or high and holds
  const slope = upright + fine * 0.09 + grain * 0.06;
  const layer = std.fract(world.y * 1.15 + broad * 1.4 + fine * 0.35);
  const bands = std.smoothstep(0.1, 0.18, layer) - std.smoothstep(0.55, 0.62, layer) * 0.6;
  const stone = std.mix(ROCK, RUST, std.smoothstep(0, 0.5, warm)) * (0.82 + bands * 0.3);
  color = std.mix(color, stone, std.smoothstep(0.82, 0.77, slope));
  const cold = std.max((-0.46 - warm) * 5, (world.y - 6 - warm * 3.4 - fine * 0.7) * 1.1);
  const snow = std.smoothstep(0.4, 0.58, std.saturate(cold) + grain * 0.35 + fine * 0.12);
  const holds = std.smoothstep(0.7, 0.74, slope) * std.smoothstep(0, 0.12, above);
  return std.mix(color, d.vec3f(0.88, 0.91, 0.96), snow * holds);
};

/** How deep rivers are, in tiles. */
export const RIVER_DEPTH = 0.35;
const SHALLOW = linear('#6fc3bf');
const DEEP = linear('#14507c');
const ICE = linear('#cfe6f2');
const FOAM = linear('#f4fbff');

/** The light from water `depth` tiles deep and `out` tiles from the shore. */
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
  // Where it falls it runs white, in streaks down the slope
  const down = surface.xz * std.inverseSqrt(std.dot(surface.xz, surface.xz) + 1e-8);
  const along = std.dot(world.xz, down) * 2.2 - time.$ * 2.4;
  const streaks = perlin2d.sample(d.vec2f(along, std.dot(world.xz, d.vec2f(-down.y, down.x)) * 9));
  const rapid = std.saturate((1 - surface.y) * 3.2) * std.smoothstep(-0.25, 0.3, streaks);
  const lap = std.sin(time.$ * 1.1 + tilt.x * 5) * 0.04;
  const shore = std.smoothstep(0.22, 0.12, out + tilt.y * 0.22 + lap);
  // Ice closes in floes
  const floes =
    perlin2d.sample(world.xz * 0.45 + 31.7) * 0.2 + perlin2d.sample(world.xz * 1.7) * 0.05;
  const frozen = std.smoothstep(0.012, -0.012, warmth + 0.62 + floes);

  let color = std.mix(SHALLOW, DEEP, 1 - std.exp(-depth * 1.5));
  color = std.mix(color, FOAM, std.max(rapid * 0.85, shore * 0.7));
  color = std.mix(color, ICE * (1 + tilt.y * 0.25), frozen) * (1 - dusk.$ * 0.5);
  const roughness = std.mix(0.12, 0.6, std.max(rapid, std.max(frozen * 0.5, shore)));
  const normal = std.normalize(surface + d.vec3f(tilt.x, 0, tilt.y) * (0.09 * (1 - frozen)));
  const light = lit(color, roughness, world, normal, 0.5);
  // The sun glitters on it without burning out, and less so at night
  const peak = std.max(light.x, std.max(light.y, light.z));
  const from = 0.7 - dusk.$ * 0.56;
  const over = std.max(peak - from, 0);
  const kept = from + over / (1 + over / (0.75 - dusk.$ * 0.525));
  return ((light * kept) / std.max(peak, from)) * shade.$;
};

/** What a paint shows on a card: open ground, a road, a river, anything else, or the card's back. */
export const KIND = { ground: 0, road: 1, river: 2, other: 3, back: 4 };
/** The paint of the bottom of a tile, which shows as it turns over. */
export const UNDERSIDE = 255;

export const kindOf = (paint: number) => {
  'use gpu';
  if (paint === UNDERSIDE) return d.u32(KIND.back);
  if (paint === GRASS_SWATCH) return d.u32(KIND.ground);
  if (paint === WATER_SWATCH) return d.u32(KIND.river);
  return std.select(d.u32(KIND.other), KIND.road, (paint & 15) === ROAD_SWATCH);
};

export const CARDBOARD = linear('#f7efdf');
/** The ink of each kind, and what it shines with at night. */
export const INK = tgpu.const(
  d.arrayOf(d.vec3f, 5),
  ['#9dbb62', '#6f7286', '#62b4cf', '#f7efdf', '#e6d5b4'].map(linear),
);
export const SHINE = tgpu.const(d.arrayOf(d.vec3f, 5), [
  d.vec3f(),
  d.vec3f(0.62, 0.25, 0.05),
  d.vec3f(0.035, 0.29, 0.56),
  d.vec3f(),
  d.vec3f(),
]);
/** The rim of the card you point at. */
export const RIM = d.vec3f(1.3, 0.8, 0.17);
/** How wide the border of a card is, in tiles. */
export const BORDER = 0.05;

/**
 * A card's face, where `share` runs from 0 to 1 across it: its tile in ink on board, with open
 * ground in `ground` inside the border. In w, how far it lies inside the card's edge.
 */
export const faceOf = (kind: number, share: d.v2f, ground: d.v3f) => {
  'use gpu';
  const rim = 0.5 - std.max(std.abs(share.x - 0.5), std.abs(share.y - 0.5));
  const inside = std.mix(CARDBOARD, ground, std.smoothstep(BORDER * 0.7, BORDER, rim));
  return d.vec4f(std.select(INK.$[kind], inside, kind === KIND.ground), rim);
};
