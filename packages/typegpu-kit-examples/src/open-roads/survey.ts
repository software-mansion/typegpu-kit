// What the land asks of its tiles. Water fills every hollow to its brim and runs down from there,
// so a ridge across a valley makes a lake, and the river finds another way out. Each cell's site
// says where water stands and rivers cross, and what it is fit for, and the plan marks every cell
// that asks for something new

import { pipelines } from '@typegpu/kit';
import { d, std, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { bitOf, CELLS, NONE, opposite, STEPS, type Grid } from './grid.ts';
import { FARM, FRESH, Land, SEA, Site, STEEP, TOWN, WET, type Ground } from './land.ts';
import { RENEW, REPAINTED, type Plan } from './plan.ts';
import { SIDES } from './rules.ts';

/** What water falls from cell to cell, so that it always knows the way out. */
const FALL = 2e-4;
/** How deep water stands before a cell is a lake. */
const LAKE_DEPTH = 0.12;
/** How much higher than a lake beside it water may stand and still be the lake's shallows. */
const SHELF = 0.02;
/** Doublings that add up the rain, which reach this many cells upstream as a power of 2. */
const DOUBLINGS = 11;
/** Rain is summed in steps this fine. */
const DROPS = 16;
/** The rain that makes a river, in cells of it. */
const RIVER_RAIN = 70;
/** How steep is too steep for a street. */
const CLIFF = 0.55;
/** Set beside a cell's way down where it lies under a lake. */
const DROWNED = 8;

export function createSurvey(root: TgpuRoot, grid: Grid, land: Ground, plan: Plan) {
  const { inside, indexOf, cellAt, kernel } = grid;
  const whole = (name: string) =>
    root.createBuffer(d.arrayOf(d.u32, CELLS)).$usage('storage').$name(name);
  const downsBuffer = whole('ways down');
  const sumsBuffer = whole('rain sums');
  const gainsBuffer = root
    .createBuffer(d.arrayOf(d.atomic(d.u32), CELLS))
    .$usage('storage')
    .$name('rain gains');

  // Water starts above everything and sinks until each cell stands as low as its neighbours let it
  const water = grid.pair('water level', d.f32);
  const ways = grid.pair('way down', d.u32);
  const Flood = water.layout;
  const Ways = ways.layout;
  const ground = land.land;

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
    return Flood.$.before[i] - ground.$[i].height > LAKE_DEPTH;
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
      if ((downs.$[j] & 7) === opposite(side) && sums.$[j] > RIVER_RAIN * DROPS) return true;
    }
    return false;
  };
  /**
   * Whether a river runs from a cell to the next one down. Within a lake there is none to see, and
   * none rises right on its shore.
   */
  const runs = (i: number, next: number) => {
    'use gpu';
    if (sums.$[i] <= RIVER_RAIN * DROPS) return false;
    return !drownedAt(next) || (!drownedAt(i) && fedAt(i));
  };

  const sites = land.sitesBuffer.as('mutable');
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
        if (way === SIDES && !wet && sums.$[i] > RIVER_RAIN * DROPS) {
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
    const holds = d.vec2f(
      std.select(d.f32(0.5), 0.35, (was.kind & TOWN) !== 0),
      std.select(d.f32(0.6), 0.4, (was.kind & FARM) !== 0),
    );
    let kind = d.u32(0);
    if (site.town > holds.x) kind = kind | TOWN;
    if (site.farm > holds.y) kind = kind | FARM;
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
  const surveyed = land.sites;
  /** Marks what is fresh, and the cells around it, which may have to make way. */
  const mark = kernel('mark fresh', (i) => {
    'use gpu';
    const at = cellAt(i);
    let near = false;
    for (let y = -1; y <= 1; y++) {
      for (let x = -1; x <= 1; x++) {
        const beside = at + d.vec2i(x, y);
        if (inside(beside) && (surveyed.$[indexOf(beside)].kind & FRESH) !== 0) near = true;
      }
    }
    const asked = planned.$[i] & ~d.u32(REPAINTED);
    if ((surveyed.$[i].kind & FRESH) !== 0) planned.$[i] = d.u32(RENEW | REPAINTED);
    else planned.$[i] = asked | std.select(d.u32(0), RENEW, near);
  });

  return {
    initAsync: () => pipelines.compile([brim, sink, drain, push, pull, survey, mark]),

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

    destroy() {
      for (const made of [downsBuffer, sumsBuffer, gainsBuffer, water, ways]) made.destroy();
    },
  };
}
