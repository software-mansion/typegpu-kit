// The land under the tiles, which the pointer paints. Every cell keeps a height and a climate of its
// own, and a stroke makes something of them that depends on how near it has come

import { pipelines } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { Hit } from './aim.ts';
import { CELLS, STEPS, type Grid } from './grid.ts';
import { SIDES } from './rules.ts';

/** What a stroke makes of the land, each from -1 to 1, and 0 to leave it as it is. */
export const Climate = d.struct({
  towns: d.f32,
  water: d.f32,
  hills: d.f32,
  warmth: d.f32,
  woods: d.f32,
  /** 1 to make a plain first, with nothing of what the land had. */
  clears: d.f32,
});

export const Land = d.struct({
  height: d.f32,
  /** How much of a town it would hold, above 0.06 or so some. */
  town: d.f32,
  /** What it adds to the rivers. */
  rain: d.f32,
  /** From -1 for snow to 1 for desert. */
  warmth: d.f32,
  woods: d.f32,
  /** The last stroke that gave its tile something new to fit. */
  stroke: d.u32,
});

/** The land as the stroke found it, which tells what it makes of it. */
const Found = d.struct({
  land: Land,
  /** Its height with the lakes filled in. */
  dry: d.f32,
  /** How near the stroke has come, from 0 out of reach to 1. */
  near: d.f32,
});

/** What a cell's surroundings ask of its tile. */
export const Site = d.struct({
  /** How high water stands, or the ground where it is dry. */
  level: d.f32,
  /** The sides a river crosses, a bit each. */
  rivers: d.u32,
  /** The kinds below, as bits. */
  kind: d.u32,
  /** From 0 in the country to 1 among a town's streets, then from 0 there to 1 in its centre. */
  town: d.f32,
  centre: d.f32,
  farm: d.f32,
  /** How far the ground drops to the lowest neighbour or rises to the highest. */
  steep: d.f32,
  stroke: d.u32,
});

export const TOWN = 1;
export const FARM = 2;
export const WET = 4;
export const STEEP = 8;
/** Asks for something it did not before. */
export const FRESH = 16;

export const Brush = d.struct({
  radius: d.f32,
  /** Makes each stroke's land its own. */
  seed: d.f32,
  stroke: d.u32,
  /** 1 to make new land, or 0 to paint the land there is. */
  fresh: d.u32,
  /** How far from `middle` the whole map is painted, or 0 while only the pointer paints. */
  reach: d.f32,
  middle: d.vec2f,
  /** How bright the ring around what the pointer would paint is, and the frame of its cell. */
  ring: d.f32,
  frame: d.f32,
  /** 1 to take the climate of each cell from a map of noise, rather than the one below. */
  varied: d.u32,
  climate: d.align(16, Climate),
});

/** The sea's level, at the map's edge. */
export const SEA = 0;
/** The radius of a brush, in cells, that raises whole mountains. Smaller ones raise lower ones. */
const MOUNTAINOUS = 15;
/** How far the highest mountains rise, and at least those that are painted. */
const PEAK = 8.1;
const RIDGE = 4.2;
/** The heights from which mountains grow less when they are raised again, and no more. */
const SUMMITS = d.vec2f(3, 9);
/** How far below its rim a lake's bed lies, and how far over the water the ground that fills one. */
const BED = 2.2;
const ASHORE = 0.3;
/** How much a cell may rise over the next where the land is levelled, which is fit for streets. */
const GRADE = 0.14;
/** What is left of the land's slopes where it is made a plain. */
const PLAIN_TILT = 0.15;
/** Points around the brush that are asked for the lowest, and rings of them within it. */
const RIMS = 24;
const RINGS = 4;
/** Passes that level the land. */
const LEVELS = 96;
/** How far in from the brush's edge its paint is whole, as a share of the radius. */
const EDGE = 0.45;
/** What paint makes of the warmth and the woods, at most. */
const PAINT_STRENGTH = { warmth: 1.2, woods: 1.3 };
/** What it makes of a town at its edge, in its middle and where it takes one away. */
const TOWNS = { edge: 0.28, middle: 0.42, none: -0.45 };

export type Ground = ReturnType<typeof createLand>;

export function createLand(root: TgpuRoot, grid: Grid) {
  const { inside, indexOf, cellAt, kernel } = grid;
  const landBuffer = root.createBuffer(d.arrayOf(Land, CELLS)).$usage('storage').$name('land');
  const foundBuffer = root.createBuffer(d.arrayOf(Found, CELLS)).$usage('storage').$name('found');
  const sitesBuffer = root.createBuffer(d.arrayOf(Site, CELLS)).$usage('storage').$name('sites');
  const sites = sitesBuffer.as('readonly');
  const aimBuffer = root.createBuffer(Hit).$usage('storage').$name('aim');
  const brush = root.createUniform(Brush);

  const noiseAt = (at: d.v2f, scale: number, apart: number) => {
    'use gpu';
    return perlin2d.sample(at * scale + brush.$.seed * 7.13 + apart);
  };
  /** How far mountains rise over the land: by `least`, more along their ridges, and roughly. */
  const peakAt = (at: d.v2f, rough: number, least: number) => {
    'use gpu';
    const crest = std.saturate(1 - std.abs(noiseAt(at, 0.043, 77.1)) * 2.4);
    return std.mix(least, PEAK, crest * crest) + rough * 1.6;
  };

  /** The land that the noise makes of a cell. */
  const madeAt = (at: d.v2f) => {
    'use gpu';
    const rough = noiseAt(at, 0.13, 41.3);
    const peaks = std.smoothstep(0.02, 0.5, noiseAt(at, 0.021, 57.9) * 1.5);
    const made = Land();
    made.height =
      1.1 +
      noiseAt(at, 0.016, 3.1) * 3.4 +
      noiseAt(at, 0.052, 19.7) * 1.3 +
      rough * 0.45 +
      noiseAt(at, 0.31, 73.9) * 0.14 +
      peaks * peakAt(at, rough, 1.6);
    made.rain = 0.5 + peaks * 1.6;
    // Towns keep to the low ground
    const high = std.smoothstep(3.5, 5, made.height);
    made.town = noiseAt(at, 0.05, 17.3) - peaks * 0.4 - high * 2 + 0.02;
    made.warmth = noiseAt(at, 0.015, 91.7) * 1.5;
    made.woods = noiseAt(at, 0.06, 113.9) * 2;
    made.stroke = brush.$.stroke;
    return made;
  };

  /**
   * The climate that a `varied` brush gives a cell: towns with fields around them, and lakes, low
   * hills and woods between. It all but levels what was there, so that strokes never pile up.
   */
  const variedAt = (at: d.v2f) => {
    'use gpu';
    const lie = noiseAt(at, 0.052, 131.1);
    const hills = std.smoothstep(0.2, 0.44, lie);
    const water = std.smoothstep(-0.28, -0.38, lie);
    const towns = noiseAt(at, 0.052, 157.7) * 5 + 1.25 - (hills + water) * 2;
    return Climate({
      towns: std.clamp(towns, -1, 1),
      water,
      hills: hills * 0.45,
      warmth: std.clamp(noiseAt(at, 0.019, 171.3) * 1.5 + 0.08, -1, 1),
      woods: std.clamp(noiseAt(at, 0.06, 193.9) * 3, -1, 1),
      clears: 0.75,
    });
  };

  const land = landBuffer.as('mutable');
  const found = foundBuffer.as('mutable');
  const even = grid.pair('levels', d.f32);
  const Levels = even.layout;

  /** Keeps the land as it is for a stroke to start from. */
  const find = kernel('find land', (i) => {
    'use gpu';
    const here = Land(land.$[i]);
    const site = sites.$[i];
    let dry = here.height;
    // A lake that has been painted over since is not known yet
    if ((site.kind & WET) !== 0 && site.stroke === here.stroke) dry = site.level + ASHORE;
    found.$[i] = Found({ land: here, dry, near: 0 });
    Levels.$.after[i] = dry;
  });

  /** Lets earth slide down wherever a cell rises more than `GRADE` over the next. */
  const slide = kernel('level land', (i) => {
    'use gpu';
    const at = cellAt(i);
    const here = Levels.$.before[i];
    let slides = d.f32(0);
    for (let side = d.u32(0); side < SIDES; side++) {
      const beside = at + STEPS.$[side];
      if (!inside(beside)) continue;
      const rise = Levels.$.before[indexOf(beside)] - here;
      slides += std.sign(rise) * std.max(std.abs(rise) - GRADE, 0);
    }
    Levels.$.after[i] = here + slides * 0.24;
  });

  const aimed = aimBuffer.as('readonly');
  /** What the stroke makes of a cell that it has come `near`. */
  const paintedAt = (i: number, at: d.v2f, near: number) => {
    'use gpu';
    let climate = Climate(brush.$.climate);
    if (brush.$.varied !== 0) climate = variedAt(at);
    const was = Land(found.$[i].land);
    const rough = noiseAt(at, 0.13, 41.3);
    const grain = noiseAt(at, 0.31, 73.9);
    // Ragged edges rather than a ring
    const ragged = near * (1 + rough + grain * 0.5);
    const share = std.smoothstep(0, EDGE, ragged);
    const clear = share * climate.clears;
    // Levelled any lower, it would be a crater that fills up
    let rim = std.select(aimed.$.rim, aimed.$.low, climate.clears > 0);
    if (brush.$.reach > 0) rim = SEA;

    // A town levels the ground it needs, and fills in water up to its edge
    const here = Land(was);
    const fills = std.saturate(std.max(climate.clears, std.max(climate.towns, -climate.water)));
    const levels = std.saturate(std.max(climate.clears, std.max(climate.towns, -climate.hills)));
    const bank = std.smoothstep(0, EDGE / 2, ragged) * fills;
    here.height = std.mix(here.height, found.$[i].dry, bank);
    const graded = Levels.$.before[i];
    here.height = std.mix(here.height, graded, share * levels);
    // A plain falls a little the way the land did, so that it drains
    const low = rim + ASHORE + (graded - rim) * PLAIN_TILT + rough * 0.1;
    here.height = std.mix(here.height, low, clear);
    if (climate.hills > 0) {
      const grand = std.select(std.saturate(brush.$.radius / MOUNTAINOUS), 1, brush.$.reach > 0);
      const room = 1 - std.smoothstep(SUMMITS.x, SUMMITS.y, was.height);
      const rises = climate.hills * grand * room * std.smoothstep(0, 1, near);
      here.height += peakAt(at, rough, RIDGE) * rises;
      here.rain = std.mix(here.rain, 2.1, share * climate.hills);
    }
    if (climate.water > 0) {
      const bed = std.min(here.height, rim - BED - rough);
      here.height = std.mix(here.height, bed, share * climate.water);
    }
    const rain = std.select(d.f32(0.3), 1.5, climate.water > 0);
    here.rain = std.mix(here.rain, rain, share * std.abs(climate.water));

    const dense = std.mix(TOWNS.edge, TOWNS.middle, std.smoothstep(0.3, 1, near));
    const town = dense + noiseAt(at, 0.05, 17.3) * (0.1 + near * 0.4);
    const towns = std.select(TOWNS.none, town, climate.towns > 0);
    here.town = std.mix(std.mix(was.town, -0.2, clear), towns, share * std.abs(climate.towns));
    const warmth =
      std.sign(climate.warmth) * PAINT_STRENGTH.warmth + noiseAt(at, 0.015, 91.7) * 0.5;
    here.warmth = std.mix(was.warmth * (1 - clear), warmth, share * std.abs(climate.warmth));
    const woods = std.sign(climate.woods) * PAINT_STRENGTH.woods + noiseAt(at, 0.06, 113.9);
    here.woods = std.mix(was.woods * (1 - clear), woods, share * std.abs(climate.woods));

    // A climate leaves the tiles as they lie
    const moved = std.abs(here.height - was.height) > 0.06;
    const settled = std.abs(here.town - was.town) > 0.06 && std.max(here.town, was.town) > 0;
    if (moved || settled) here.stroke = brush.$.stroke;
    return here;
  };

  const paint = kernel('paint land', (i) => {
    'use gpu';
    const at = d.vec2f(cellAt(i)) + 0.5;
    let near = found.$[i].near;
    if (brush.$.reach > 0) {
      near = std.max(near, std.step(std.distance(at, brush.$.middle), brush.$.reach));
    } else if (aimed.$.on !== 0) {
      const along = aimed.$.now - aimed.$.before;
      const share = std.dot(at - aimed.$.before, along) / std.max(std.dot(along, along), 1e-6);
      const away = std.distance(at, aimed.$.before + along * std.saturate(share));
      near = std.max(near, 1 - away / brush.$.radius);
    }
    if (near <= 0) return;
    found.$[i].near = near;
    if (brush.$.fresh !== 0) land.$[i] = madeAt(at);
    else land.$[i] = paintedAt(i, at, near);
  });

  const asFound = foundBuffer.as('readonly');
  const dryAt = (at: d.v2i) => {
    'use gpu';
    return asFound.$[indexOf(std.clamp(at, d.vec2i(0), d.vec2i(d.i32(grid.now.$.size) - 1)))].dry;
  };
  /** The height of the land as the stroke found it, at a point in cells. */
  const heightAt = (at: d.v2f) => {
    'use gpu';
    const low = std.floor(at - 0.5);
    const share = at - 0.5 - low;
    const cell = d.vec2i(low);
    const near = std.mix(dryAt(cell), dryAt(cell + d.vec2i(1, 0)), share.x);
    const far = std.mix(dryAt(cell + d.vec2i(0, 1)), dryAt(cell + d.vec2i(1, 1)), share.x);
    return std.mix(near, far, share.y);
  };
  /** The lowest the land was on a ring around a point in cells, `share` of the brush's radius wide. */
  const rimAt = (at: d.v2f, share: number) => {
    'use gpu';
    let lowest = d.f32(1e6);
    for (let k = 0; k < RIMS; k++) {
      const turn = (d.f32(k) / RIMS) * Math.PI * 2;
      const there = at + d.vec2f(std.cos(turn), std.sin(turn)) * (brush.$.radius * share);
      const height = std.select(d.f32(SEA), heightAt(there), inside(d.vec2i(std.floor(there))));
      lowest = std.min(lowest, height);
    }
    return lowest;
  };
  /** The lowest it was where the brush's paint is whole. */
  const lowAt = (at: d.v2f) => {
    'use gpu';
    let lowest = heightAt(at);
    for (let k = 1; k <= RINGS; k++) {
      lowest = std.min(lowest, rimAt(at, ((1 - EDGE) * d.f32(k)) / RINGS));
    }
    return lowest;
  };

  return {
    land: landBuffer.as('readonly'),
    sites,
    sitesBuffer,
    aim: aimBuffer,
    brush,
    heightAt,
    rimAt,
    lowAt,

    initAsync: () => pipelines.compile([find, slide, paint]),

    /** Starts a stroke from the land as it is. One that `levels` it needs to know how first. */
    begin(pass: TgpuComputePass, levels: boolean) {
      even.start(pass);
      find.run(pass);
      for (let k = 0; k < (levels ? LEVELS : 0); k++) {
        even.bind(pass);
        slide.run(pass);
        even.swap();
      }
    },

    /**
     * Paints the land where the pointer is, or the whole map as far as the brush's `reach`. What it
     * makes of a cell depends on how near the stroke has come and not on how long it stays.
     */
    paint(pass: TgpuComputePass) {
      even.bind(pass);
      paint.run(pass);
    },

    reset() {
      for (const made of [landBuffer, sitesBuffer]) made.clear();
    },

    destroy() {
      for (const made of [landBuffer, foundBuffer, sitesBuffer, aimBuffer, even]) made.destroy();
    },
  };
}
