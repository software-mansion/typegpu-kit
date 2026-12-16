// What everything is made of. The ground has no texture: its colour follows from its climate, its
// height, its slope and how near water lies, so painting the land changes it as it rises

import { materials, shading } from '@typegpu/kit';
import { hexToRgb, srgbToLinear } from '@typegpu/color';
import { perlin2d, randf } from '@typegpu/noise';
import { d, std, tgpu } from 'typegpu';
import { GRASS_SWATCH, colorOf, isSwatch, isTinted } from './paint.ts';
import { ROAD_SWATCH, WATER_SWATCH } from './rules.ts';
import { CARD } from './shown.ts';

/** Seconds, for the water and the clouds. */
export const time = tgpu.accessor(d.f32);
/** From 0 by day to 1 at night. */
export const dusk = tgpu.accessor(d.f32);
/** From 0 to 1 while you choose a tile, which leaves the land around the heap in the shade. */
export const focus = tgpu.accessor(d.f32);
/** The light of lamps and cars over a point of the world. */
export const lamplight = tgpu.slot<(world: d.v3f) => d.v3f>();

/** What the shade leaves of the light while you choose. */
const SHADE = 0.66;
export const shaded = () => {
  'use gpu';
  return std.mix(1, SHADE, focus.$);
};

/** The light from a surface: the sun's and the sky's, and what lamps `near` it add. */
const lit = (color: d.v3f, roughness: number, world: d.v3f, normal: d.v3f, near: number) => {
  'use gpu';
  const light = shading.shade(materials.glossy(color, roughness), shading.pointAt(world, normal));
  return (light + color * lamplight.$(world) * near) * shaded();
};

const linear = (hex: string) => srgbToLinear(hexToRgb(hex));
/** An sRGB colour and how rough it is. */
const swatch = (hex: string, roughness = 0.85) => d.vec4f(linear(hex), roughness);

/** Colour by swatch, in the order of the kit's texture. Those no model here uses are grey. */
const SWATCHES = tgpu.const(
  d.arrayOf(d.vec4f, 16),
  Array.from({ length: 16 }, (_, column) => {
    switch (column) {
      case 0: // paths, trunks and rocks
        return swatch('#9c7350');
      case 4: // kerbs
        return swatch('#d8cab4');
      case 5:
        return swatch('#efeff2');
      case 8: // sand
        return swatch('#e2c68c');
      case 10: // road markings
        return swatch('#f0eee6');
      case 12: // roads
        return swatch('#3d4356', 0.7);
      default:
        return swatch('#9a9aa2');
    }
  }),
);

const MEADOW = linear('#86a84e');
const MOSS = linear('#5f8a3f');
const STRAW = linear('#c2ab5c');
const DUNE = linear('#dfb878');
const TUNDRA = linear('#98a07a');
const SNOW = linear('#f1f5fb');
const BEACH = linear('#e3cf9f');
const ROCK = linear('#8b8880');
const RUST = linear('#b0714a');

/** Crops by number from 1: wheat, greens, lavender, rape and ploughed earth. */
export const CROPS = 5;
const CROP = tgpu.const(d.arrayOf(d.vec3f, CROPS + 1), [
  d.vec3f(),
  linear('#dcb552'),
  linear('#6ea24a'),
  linear('#9a7fc4'),
  linear('#e6cf3e'),
  linear('#8d6544'),
]);
/** Rows a tile is sown in. */
const ROWS = 5;

const SHALLOW = linear('#6fc3bf');
const DEEP = linear('#14507c');
const ICE = linear('#cfe6f2');
const FOAM = linear('#f4fbff');

/** Ripples as noise cells per tile, their drift in tiles a second and how far they tilt the water. */
const RIPPLES = { scale: 2.3, drift: 0.22, tilt: 0.09 };

/** A vertex's colour and roughness. Leaves take the tint. */
export const paintedWith = (paint: number, tint: d.v3f) => {
  'use gpu';
  if (isSwatch(paint)) {
    if ((paint & 15) === GRASS_SWATCH) return d.vec4f(tint, 0.9);
    return d.vec4f(SWATCHES.$[paint & 15]);
  }
  const color = srgbToLinear(colorOf(paint));
  return d.vec4f(color * std.select(d.vec3f(1), tint, isTinted(paint)), 0.75);
};

/**
 * Open ground: `wide` is how much of it a pixel spans, `above` how far it lies over the water nearby
 * and `upright` how much its slope faces up, from 0 to 1.
 */
const groundAt = (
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
  // Seen from near it has a grain, which goes before it is finer than pixels
  const near = std.saturate(1.3 - std.length(wide) * 5);
  const grain = perlin2d.sample(world.xz * 3.1 + 7.7) * near;
  const warm = warmth + fine * 0.12 + broad * 0.15;

  let color = std.mix(MEADOW, MOSS, std.saturate(broad * 1.3 + 0.5));
  color = std.mix(color, STRAW, std.smoothstep(0.12, 0.5, warm));
  color = std.mix(color, DUNE, std.smoothstep(0.45, 0.8, warm));
  color = std.mix(color, TUNDRA, std.smoothstep(-0.12, -0.4, warm));

  // Crops grow in rows, which melt into one colour once they are finer than pixels
  const rows = std.select(world.z, world.x, crop.y > 0.5) * ROWS;
  const sharp = std.saturate(1.4 - std.select(wide.y, wide.x, crop.y > 0.5) * ROWS * 2);
  const furrow = std.sin(rows * Math.PI * 2) * 0.5 + 0.5;
  const sown = CROP.$[d.u32(crop.x)] * (1 - furrow * 0.42 * sharp - 0.12 * (1 - sharp));
  color = std.mix(color, sown, crop.z);

  color *= 1 + fine * 0.14 + std.sign(grain) * std.smoothstep(0.04, 0.12, std.abs(grain)) * 0.05;
  color = std.mix(color, BEACH, std.smoothstep(0.2, 0.06, above + fine * 0.05));

  const bare = std.smoothstep(0.82, 0.77, upright + fine * 0.09 + grain * 0.06);
  const layer = std.fract(world.y * 1.15 + broad * 1.4 + fine * 0.35);
  const bands = std.smoothstep(0.1, 0.18, layer) - std.smoothstep(0.55, 0.62, layer) * 0.6;
  const stone = std.mix(ROCK, RUST, std.smoothstep(0, 0.5, warm)) * (0.82 + bands * 0.3);
  color = std.mix(color, stone, bare);

  // Snow lies in the cold and high up, where it does not slide off
  const line = 6 + warm * 3.4 + fine * 0.7;
  const cold = std.smoothstep(-0.46, -0.66, warm);
  const high = std.smoothstep(line, line + 0.9, world.y);
  const holds = std.smoothstep(0.7, 0.74, upright + fine * 0.09 + grain * 0.05);
  // Its edge is a drift's, not a mist's
  const lies = std.max(cold, high) + grain * 0.35 + fine * 0.12;
  const drift = std.smoothstep(0.4, 0.58, lies) * holds;
  return std.mix(color, SNOW, drift * std.smoothstep(0, 0.12, above));
};

/** How deep rivers are, in tiles. */
export const RIVER_DEPTH = 0.35;
/** Where the glare on water starts to be held back, and the most there is past that. */
const DAZZLE = { from: 0.7, most: 0.75 };

/**
 * The light from water `depth` tiles deep and `out` tiles from the shore. Where it falls it runs
 * white.
 */
export const waterLit = (
  world: d.v3f,
  surface: d.v3f,
  depth: number,
  out: number,
  warmth: number,
) => {
  'use gpu';
  const at = world.xz * RIPPLES.scale;
  const drift = time.$ * RIPPLES.drift * RIPPLES.scale;
  const tilt = d.vec2f(
    perlin2d.sample(at + d.vec2f(drift, 0)),
    perlin2d.sample(at.yx + d.vec2f(7.3, drift)),
  );
  const normal = std.normalize(surface + d.vec3f(tilt.x, 0, tilt.y) * RIPPLES.tilt);

  const steep = std.saturate((1 - surface.y) * 3.2);
  const down = std.normalize(surface.xz + d.vec2f(1e-5, 0));
  const along = std.dot(world.xz, down);
  const aside = std.dot(world.xz, d.vec2f(-down.y, down.x));
  const streaks = perlin2d.sample(d.vec2f(along * 2.2 - time.$ * 2.4, aside * 9));
  const rapid = steep * std.smoothstep(-0.25, 0.3, streaks);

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
  const light = lit(color, roughness, world, std.normalize(std.mix(normal, surface, frozen)), 0.5);
  // The sun glitters on it without burning out
  const from = DAZZLE.from * std.mix(1, 0.2, dusk.$);
  const over = std.max(std.max(light.x, std.max(light.y, light.z)) - from, 0);
  const kept = from + over / (1 + over / (DAZZLE.most * std.mix(1, 0.3, dusk.$)));
  return (light * kept) / (from + over);
};

/** Card, the ink that roads and rivers are printed in, and how much of the ground shows through. */
const CARDBOARD = linear('#f7efdf');
const BACK = linear('#e6d5b4');
const EARTH = linear('#8a6a4c');
const ROAD_INK = linear('#6f7286');
const RIVER_INK = linear('#62b4cf');
const GROUND_INK = linear('#9dbb62');
/** What the inks shine with at night. */
const ROAD_SHINE = d.vec3f(0.62, 0.25, 0.05);
const RIVER_SHINE = d.vec3f(0.035, 0.29, 0.56);
const TINT = 0.4;
/** The rim of the card you point at. */
const YOURS = d.vec3f(1.3, 0.8, 0.17);
/** How wide the border of a card is, in tiles. */
const BORDER = 0.05;

/** The paint of the bottom of a tile, which shows as it turns over. */
export const UNDERSIDE = 255;

/** The light from a card nobody has settled on: the tile in pale ink on board. */
const cardLit = (
  world: d.v3f,
  normal: d.v3f,
  paint: number,
  ground: d.v3f,
  share: d.v2f,
  yours: number,
) => {
  'use gpu';
  const rim = 0.5 - std.max(std.abs(share.x - 0.5), std.abs(share.y - 0.5));
  const printed = std.smoothstep(BORDER * 0.7, BORDER, rim);
  let color = std.mix(CARDBOARD, std.mix(CARDBOARD, ground, TINT), printed);

  let shine = d.vec3f();
  if (paint === WATER_SWATCH) {
    color = d.vec3f(RIVER_INK);
    shine = d.vec3f(RIVER_SHINE);
  } else if ((paint & 15) === ROAD_SWATCH) {
    color = d.vec3f(ROAD_INK);
    shine = d.vec3f(ROAD_SHINE);
  } else if (paint !== GRASS_SWATCH) color = d.vec3f(CARDBOARD);
  const edge =
    yours * std.smoothstep(BORDER * 1.9, BORDER * 1.6, rim) * std.smoothstep(0.3, 0.6, normal.y);
  // The shade is for the land, not for the heap
  const light = std.mix(lit(color, 0.7, world, normal, d.f32(1)) / shaded(), YOURS, edge);
  return light + shine * (dusk.$ * (0.45 + std.max(normal.y, 0) * 0.55));
};

/** What a card to choose shows: its tile as it will be, on board. */
const PRINT = { ground: linear('#8fb252'), road: linear('#4a4f63'), mark: linear('#f6f3ea') };
/** Where the light on the cards comes from, whichever way the sun stands. */
const LAMP = std.normalize(d.vec3f(-0.5, 1, 0.45));

/** The light from a card to choose, under the pointer with `over` at 1. */
export const chosenLit = (normal: d.v3f, paint: number, share: d.v2f, over: number) => {
  'use gpu';
  const rim = 0.5 - std.max(std.abs(share.x - 0.5), std.abs(share.y - 0.5));
  const printed = std.smoothstep(BORDER * 0.9, BORDER * 1.1, rim);
  // Roads and rivers run on to the edge, which says where they lead
  let color = d.vec3f(PRINT.mark);
  if (paint === UNDERSIDE) color = std.mix(CARDBOARD, BACK, printed);
  else if (paint === WATER_SWATCH) color = d.vec3f(RIVER_INK);
  else if ((paint & 15) === ROAD_SWATCH) color = d.vec3f(PRINT.road);
  else if (paint === GRASS_SWATCH) color = std.mix(CARDBOARD, PRINT.ground, printed);
  const light = 0.62 + 0.5 * std.saturate(std.dot(std.normalize(normal), LAMP));
  const shown = color * light * (1 - dusk.$ * 0.35);
  return std.mix(shown, YOURS, (1 - printed) * over);
};

/**
 * The light from a deck, `rise` tiles up it. Each card's edge has the colour of its `kind`: 0 for
 * open ground, 1 for a road and 2 for a river.
 */
export const deckLit = (world: d.v3f, normal: d.v3f, rise: number, kind: number) => {
  'use gpu';
  const card = rise / CARD;
  const pixel = std.max(std.fwidth(card), 1e-4);
  // Under the last card is the earth
  let color = std.select(BACK, EARTH, rise < 0);
  let shine = d.vec3f();
  if (normal.y < 0.5 && rise >= 0) {
    let ink = d.vec3f(GROUND_INK);
    if (kind === 1) {
      ink = d.vec3f(ROAD_INK);
      shine = d.vec3f(ROAD_SHINE);
    } else if (kind === 2) {
      ink = d.vec3f(RIVER_INK);
      shine = d.vec3f(RIVER_SHINE);
    }
    const part = std.fract(card);
    const gap =
      std.smoothstep(0.34, 0.1, std.min(part, 1 - part)) * std.saturate(1.6 - pixel * 3.2);
    color = std.mix(std.mix(ink, CARDBOARD, 0.18), CARDBOARD, gap);
    shine *= (1 - gap) * 0.35;
  }
  return lit(color, 0.8, world, normal, d.f32(1)) / shaded() + shine * dusk.$;
};

/** The light from a tile, or from the card of one while `guess` is 1, or 2 under the pointer. */
export const tileLit = (
  world: d.v3f,
  meshNormal: d.v3f,
  paint: number,
  guess: number,
  warmth: number,
  above: number,
  crop: d.v3f,
  share: d.v2f,
  upright: number,
) => {
  'use gpu';
  // The banks of a river are walls of grass, which the ground around lights
  const bank = std.abs(meshNormal.y) < 0.15;
  const up = d.vec3f(0, 1, 0);
  const normal = std.normalize(std.select(meshNormal, meshNormal + up, bank));
  const wide = std.fwidth(world.xz);
  let ground = d.vec3f();
  if (paint === GRASS_SWATCH) {
    ground = groundAt(world, wide, std.select(upright, 1, bank), warmth, above, crop);
  }
  if (paint === UNDERSIDE) {
    // Lit from around, as thin card is
    return lit(BACK, 0.8, world, std.normalize(d.vec3f(0, 1.4, 0) + meshNormal), d.f32(1));
  }
  if (guess > 0.5) return cardLit(world, normal, paint, ground, share, std.saturate(guess - 1));
  if (paint === WATER_SWATCH) return waterLit(world, normal, RIVER_DEPTH, d.f32(1), warmth);
  let color = d.vec3f(ground);
  let roughness = d.f32(0.92);
  if (paint !== GRASS_SWATCH) {
    const swatched = SWATCHES.$[paint & 15];
    color = d.vec3f(swatched.xyz);
    roughness = swatched.w;
  }
  return lit(color, roughness, world, normal, d.f32(1));
};

/** What shines on a piece at night. */
export const SHINES = { nothing: 0, windows: 1, headlights: 2, lamp: 3 };
const WARM = d.vec3f(1, 0.62, 0.26);
const PALE = d.vec3f(0.85, 0.92, 1);
const RED = d.vec3f(1, 0.06, 0.03);
/** Windows per tile along a wall and up it, how much of its share each fills, and how many are lit. */
const PANES = d.vec2f(7, 7.5);
const PANE = d.vec2f(0.28, 0.3);
const AWAKE = 0.55;
/** The top of a ground floor, which has shop windows where its walls are dark. */
const SHOPFRONT = 0.3;

/**
 * The light from anything that stands or drives. `at` and `facing` are the place and the normal
 * on the model itself, and `seed` makes its windows its own.
 */
export const pieceLit = (
  world: d.v3f,
  normal: d.v3f,
  painted: d.v4f,
  at: d.v3f,
  facing: d.v3f,
  shines: number,
  seed: number,
) => {
  'use gpu';
  const along = std.select(at.x, at.z, std.abs(facing.x) > std.abs(facing.z));
  const panes = d.vec2f(along, at.y - SHOPFRONT) * PANES;
  const soft = std.max(std.fwidth(panes), d.vec2f(1e-4));
  const inside = std.saturate((PANE - std.abs(std.fract(panes) - 0.5)) / soft + 0.5);
  const light = lit(painted.xyz, painted.w, world, std.normalize(normal), std.exp(at.y * -2));
  if (dusk.$ <= 0 || shines === SHINES.nothing) return light;

  let shine = d.vec3f();
  if (shines === SHINES.windows) {
    if (std.abs(facing.y) > 0.3) return light;
    const color = painted.xyz;
    randf.seed3(d.vec3f(std.floor(panes), seed + std.round(facing.x) * 3 + std.round(facing.z)));
    const awake = std.select(d.f32(0), 1, randf.sample() < AWAKE);
    const tone = std.mix(WARM, PALE, randf.sample() ** 4) * (0.6 + randf.sample());
    // Walls of glass are lit all over, and others where a window would be
    const glass = color.z > color.x * 1.9;
    const shop = color.x < 0.1 && at.y < SHOPFRONT && color.z < color.x * 1.6;
    if (glass) shine = tone * (0.12 + awake * 0.5);
    else if (shop) shine = WARM * 0.75;
    else if (color.x > 0.45 && at.y > 0.08) shine = tone * (inside.x * inside.y * awake * 1.5);
  } else if (shines === SHINES.headlights) {
    const band = at.y > 0.035 && at.y < 0.085;
    if (band && facing.z > 0.6) shine = PALE * 3;
    else if (band && facing.z < -0.6) shine = RED * 2.2;
  } else if (at.y > 0.55 && at.z < -0.05) shine = WARM * 6;
  return light + shine * dusk.$;
};
