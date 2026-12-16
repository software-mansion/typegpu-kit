// The land under the tiles, which the pointer paints. Every cell keeps a height and a climate of its
// own. Water fills every hollow to its brim and runs down from there, so a ridge across a valley
// makes a lake, and the river finds another way out. What each cell then asks of its tile goes to
// the wave, with a mark on every cell that asks for something new

import { pipelines } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { bitOf, CELLS, NONE, opposite, STEPS, type Grid } from './grid.ts';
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

const Land = d.struct({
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
const FARM = 2;
export const WET = 4;
export const STEEP = 8;
/** Asks for something it did not before. */
const FRESH = 16;

/** What the planner asks of a cell: the sides a road must cross, and how. */
export const PINNED = 1 << 4;
export const RENEW = 1 << 5;
/** Set where a heap came down by chance: anything goes there, and roads may end. */
export const WILD = 1 << 6;
/** Set where the land has just changed, and a town on it fills up with streets. */
export const PAINTED = 1 << 7;
/** The bits that hold 1 more than the variant you chose for a cell, and how far up they are. */
export const CHOSEN = 0xff00;
export const CHOICE = 8;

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

/** Where the pointer's ray meets the land, in cells, now and a frame before. */
export const Aim = d.struct({
  before: d.vec2f,
  now: d.vec2f,
  on: d.u32,
  /** The lowest the land has been around the stroke, which holds no water above that. */
  rim: d.f32,
  /** The lowest it has been under the stroke, where water still found its way out. */
  low: d.f32,
});

/** How wide the frame of the cell you point at is, in cells. */
const FRAME = 0.05;
/** The sea's level, at the map's edge. */
const SEA = 0;
/** What water falls from cell to cell, so that it always knows the way out. */
const FALL = 2e-4;
/** How deep water stands before a cell is a lake. */
const DEEP = 0.12;
/** How much higher than a lake beside it water may stand and still be the lake's shallows. */
const SHELF = 0.02;
/** Doublings that add up the rain, which reach this many cells upstream as a power of 2. */
const DOUBLINGS = 11;
/** Rain is summed in steps this fine. */
const DROPS = 16;
/** The rain that makes a river, in cells of it. */
const SPRING = 70;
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
const FALLS = 0.15;
/** Points around the brush that are asked for the lowest, and rings of them within it. */
const RIMS = 24;
const RINGS = 4;
/** Passes that level the land. */
const LEVELS = 96;
/** How far in from the brush's edge its paint is whole, as a share of the radius. */
const EDGE = 0.45;
/** What paint makes of the warmth and the woods, at most. */
const PAINTS = { warmth: 1.2, woods: 1.3 };
/** What it makes of a town at its edge, in its middle and where it takes one away. */
const TOWNS = { edge: 0.28, middle: 0.42, none: -0.45 };
/** How steep is too steep for a street. */
const CLIFF = 0.55;

/** Set beside a cell's way down where it lies under a lake. */
const DROWNED = 8;

export type Ground = ReturnType<typeof createLand>;

export function createLand(root: TgpuRoot, grid: Grid) {
  const { inside, indexOf, cellAt, kernel } = grid;
  const whole = (name: string) =>
    root.createBuffer(d.arrayOf(d.u32, CELLS)).$usage('storage').$name(name);
  const landBuffer = root.createBuffer(d.arrayOf(Land, CELLS)).$usage('storage').$name('land');
  const foundBuffer = root.createBuffer(d.arrayOf(Found, CELLS)).$usage('storage').$name('found');
  const sitesBuffer = root.createBuffer(d.arrayOf(Site, CELLS)).$usage('storage').$name('sites');
  const known = sitesBuffer.as('readonly');
  const downsBuffer = whole('ways down');
  const sumsBuffer = whole('rain sums');
  const gainsBuffer = root
    .createBuffer(d.arrayOf(d.atomic(d.u32), CELLS))
    .$usage('storage')
    .$name('rain gains');
  const plan = whole('plan');
  const aimBuffer = root.createBuffer(Aim).$usage('storage').$name('aim');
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
    const site = known.$[i];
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
    const low = rim + ASHORE + (graded - rim) * FALLS + rough * 0.1;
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
    const warmth = std.sign(climate.warmth) * PAINTS.warmth + noiseAt(at, 0.015, 91.7) * 0.5;
    here.warmth = std.mix(was.warmth * (1 - clear), warmth, share * std.abs(climate.warmth));
    const woods = std.sign(climate.woods) * PAINTS.woods + noiseAt(at, 0.06, 113.9);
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

  // Water starts above everything and sinks until each cell stands as low as its neighbours let it
  const water = grid.pair('water level', d.f32);
  const ways = grid.pair('way down', d.u32);
  const Flood = water.layout;
  const Ways = ways.layout;
  const ground = landBuffer.as('readonly');

  const brim = kernel('brim', (i) => {
    'use gpu';
    const at = cellAt(i);
    const edge = d.i32(grid.now.$.size) - 1;
    const rim = at.x === 0 || at.y === 0 || at.x === edge || at.y === edge;
    Flood.$.after[i] = std.select(d.f32(1e6), std.max(ground.$[i].height, SEA), rim);
  });

  const sink = kernel('sink', (i) => {
    'use gpu';
    const at = cellAt(i);
    let lowest = d.f32(1e6);
    for (let side = d.u32(0); side < SIDES; side++) {
      const beside = at + STEPS.$[side];
      if (inside(beside)) lowest = std.min(lowest, Flood.$.before[indexOf(beside)]);
    }
    const level = std.max(ground.$[i].height, lowest + FALL);
    Flood.$.after[i] = std.min(Flood.$.before[i], level);
  });

  const downs = downsBuffer.as('mutable');
  const sums = sumsBuffer.as('mutable');
  const gains = gainsBuffer.as('mutable');

  const wetAt = (i: number) => {
    'use gpu';
    return Flood.$.before[i] - ground.$[i].height > DEEP;
  };

  const drain = kernel('drain', (i) => {
    'use gpu';
    const at = cellAt(i);
    let lowest = Flood.$.before[i];
    let way = d.u32(SIDES);
    let next = d.u32(NONE);
    for (let side = d.u32(0); side < SIDES; side++) {
      const beside = at + STEPS.$[side];
      if (!inside(beside)) continue;
      const j = indexOf(beside);
      if (Flood.$.before[j] < lowest) {
        lowest = Flood.$.before[j];
        way = side;
        next = j;
      }
    }
    // Shallows belong to the lake beside them, or rivers would run on along its shore
    const level = Flood.$.before[i];
    let drowned = wetAt(i);
    if (!drowned && level - ground.$[i].height > SHELF / 4) {
      for (let y = -2; y <= 2; y++) {
        for (let x = -2; x <= 2; x++) {
          const beside = at + d.vec2i(x, y);
          if (!inside(beside)) continue;
          const j = indexOf(beside);
          if (wetAt(j) && std.abs(Flood.$.before[j] - level) < SHELF) drowned = true;
        }
      }
    }
    downs.$[i] = way | std.select(d.u32(0), DROWNED, drowned);
    sums.$[i] = d.u32(ground.$[i].rain * DROPS + 0.5);
    Ways.$.after[i] = next;
  });

  // Each cell hands its sum to the one twice as far down as before, so a few turns reach the sea
  const push = kernel('push rain', (i) => {
    'use gpu';
    const next = Ways.$.before[i];
    if (next !== NONE) std.atomicAdd(gains.$[next], sums.$[i]);
  });
  const pull = kernel('pull rain', (i) => {
    'use gpu';
    sums.$[i] = sums.$[i] + std.atomicLoad(gains.$[i]);
    std.atomicStore(gains.$[i], 0);
    const next = Ways.$.before[i];
    let after = d.u32(NONE);
    if (next !== NONE) after = Ways.$.before[next];
    Ways.$.after[i] = after;
  });

  const drownedAt = (i: number) => {
    'use gpu';
    return (downs.$[i] & DROWNED) !== 0;
  };
  /** Whether the water of a cell comes from a river or a lake. */
  const fedAt = (i: number) => {
    'use gpu';
    for (let side = d.u32(0); side < SIDES; side++) {
      const beside = cellAt(i) + STEPS.$[side];
      if (!inside(beside)) continue;
      const j = indexOf(beside);
      if ((downs.$[j] & 7) === opposite(side) && sums.$[j] > SPRING * DROPS) return true;
    }
    return false;
  };
  /**
   * Whether a river runs from a cell to the next one down. Within a lake there is none to see, and
   * none rises right on its shore.
   */
  const runs = (i: number, next: number) => {
    'use gpu';
    if (sums.$[i] <= SPRING * DROPS) return false;
    return !drownedAt(next) || (!drownedAt(i) && fedAt(i));
  };

  const sites = sitesBuffer.as('mutable');
  const survey = kernel('survey', (i) => {
    'use gpu';
    const at = cellAt(i);
    const here = Land(ground.$[i]);
    const was = Site(sites.$[i]);
    const site = Site();
    site.level = Flood.$.before[i];
    const wet = drownedAt(i);

    let steep = d.f32(0);
    let rivers = d.u32(0);
    let way = d.u32(downs.$[i] & 7);
    for (let side = d.u32(0); side < SIDES; side++) {
      const beside = at + STEPS.$[side];
      if (!inside(beside)) {
        // It falls off the edge of the map
        if (way === SIDES && !wet && sums.$[i] > SPRING * DROPS) {
          rivers = rivers | bitOf(side);
          way = side;
        }
        continue;
      }
      const j = indexOf(beside);
      steep = std.max(steep, std.abs(Flood.$.before[j] - site.level));
      const leaves = way === side && runs(i, j);
      const comes = (downs.$[j] & 7) === opposite(side) && runs(j, i);
      if (leaves || comes) rivers = rivers | bitOf(side);
    }
    site.rivers = rivers;
    site.steep = steep;

    // Towns keep to dry and level ground
    const fits = (1 - std.smoothstep(0.3, CLIFF, steep)) * std.select(d.f32(1), 0, wet);
    site.town = std.smoothstep(0.06, 0.24, here.town) * fits;
    site.centre = std.smoothstep(0.2, 0.46, here.town) * fits;
    site.farm =
      std.smoothstep(-0.16, -0.06, here.town) * (1 - std.smoothstep(0.02, 0.1, here.town)) * fits;

    // A kind holds on a little past where it began, so that it does not come and go
    const held = d.vec2f(
      std.select(d.f32(0.5), 0.35, (was.kind & TOWN) !== 0),
      std.select(d.f32(0.6), 0.4, (was.kind & FARM) !== 0),
    );
    let kind = d.u32(0);
    if (site.town > held.x) kind = kind | TOWN;
    if (site.farm > held.y) kind = kind | FARM;
    if (wet) kind = kind | WET;
    if (steep > std.select(d.f32(CLIFF), CLIFF * 0.85, (was.kind & STEEP) !== 0)) {
      kind = kind | STEEP;
    }
    site.stroke = here.stroke;
    const changed = kind !== (was.kind & 15) || rivers !== was.rivers || here.stroke !== was.stroke;
    if (changed) kind = kind | FRESH;
    site.kind = kind;
    sites.$[i] = Site(site);
  });

  const planned = plan.as('mutable');
  /** Marks what is fresh, and the cells around it, which may have to make way. */
  const mark = kernel('mark fresh', (i) => {
    'use gpu';
    const at = cellAt(i);
    let near = false;
    for (let y = -1; y <= 1; y++) {
      for (let x = -1; x <= 1; x++) {
        const beside = at + d.vec2i(x, y);
        if (inside(beside) && (known.$[indexOf(beside)].kind & FRESH) !== 0) near = true;
      }
    }
    const asked = planned.$[i] & ~d.u32(PAINTED);
    if ((known.$[i].kind & FRESH) !== 0) planned.$[i] = d.u32(RENEW | PAINTED);
    else planned.$[i] = asked | std.select(d.u32(0), RENEW, near);
  });

  const start = foundBuffer.as('readonly');
  const dryAt = (at: d.v2i) => {
    'use gpu';
    return start.$[indexOf(std.clamp(at, d.vec2i(0), d.vec2i(d.i32(grid.now.$.size) - 1)))].dry;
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

  /** How much of the brush's ring lies over a point of the world. */
  const ringAt = (world: d.v2f) => {
    'use gpu';
    const away = std.distance(grid.cellsAt(world), aimed.$.now) - brush.$.radius;
    const pixel = std.max(std.fwidth(away), 1e-4);
    const line = std.saturate(1.5 - std.abs(away) / pixel);
    return line * brush.$.ring * d.f32(aimed.$.on);
  };

  /** How much of the frame of the cell you point at lies over a point of the world. */
  const frameAt = (world: d.v2f) => {
    'use gpu';
    const at = grid.cellsAt(world);
    const pixel = std.max(std.length(std.fwidth(at)), 1e-4);
    const inner = at - std.floor(aimed.$.now) - 0.5;
    const rim = 0.5 - std.max(std.abs(inner.x), std.abs(inner.y));
    const line = std.saturate((FRAME - rim) / pixel + 1) * std.step(0, rim);
    return line * brush.$.frame * d.f32(aimed.$.on);
  };

  return {
    land: ground,
    sites: known,
    sitesBuffer,
    plan,
    aim: aimBuffer,
    brush,
    ringAt,
    frameAt,
    heightAt,
    rimAt,
    lowAt,

    initAsync: () =>
      pipelines.compile([find, slide, paint, brim, sink, drain, push, pull, survey, mark]),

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

    /** Floods the land, for `sink` to let the water go. */
    brim(pass: TgpuComputePass) {
      water.start(pass);
      brim.run(pass);
    },

    /** Lets the water sink `passes` times. It needs as many as its longest way out has cells. */
    sink(pass: TgpuComputePass, passes: number) {
      for (let k = 0; k < passes; k++) {
        water.bind(pass);
        sink.run(pass);
        water.swap();
      }
    },

    /** Runs the rivers, and marks every cell in the plan that asks for something new. */
    survey(pass: TgpuComputePass) {
      water.bind(pass);
      ways.start(pass);
      drain.run(pass);
      for (let k = 0; k < DOUBLINGS; k++) {
        ways.bind(pass);
        push.run(pass);
        pull.run(pass);
        ways.swap();
      }
      survey.run(pass);
      mark.run(pass);
    },

    /** Forgets what every cell asked for, for a map of another size. */
    reset() {
      for (const made of [landBuffer, sitesBuffer, plan]) made.clear();
    },

    destroy() {
      const buffers = [landBuffer, foundBuffer, sitesBuffer, downsBuffer, sumsBuffer, gainsBuffer];
      for (const made of [...buffers, plan, aimBuffer, even, water, ways]) made.destroy();
    },
  };
}
