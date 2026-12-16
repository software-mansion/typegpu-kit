// Makes the roads one network. Once the map has settled, roads that lead nowhere go back to the
// fields. Then every network floods outwards at once, each over the ground that is cheapest to
// build on, and picks the cheapest place it meets another. The cells along those links are asked
// for a road and solve again. Each round leaves less than half the networks, so a few join them all

import { counters, pipelines } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import { d, std, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import type { Collapse } from './collapse.ts';
import { bitOf, CELLS, crosses, LARGEST, NONE, opposite, STEPS, type Grid } from './grid.ts';
import { TOWN, WET, type Ground } from './land.ts';
import { CHOSEN, PINNED, RENEW, REPAINTED, ROADS, WILD, type Plan } from './plan.ts';
import { riversOf, roadsOf, SIDES } from './rules.ts';

/** What a road costs over the 1 of open grass: over a river, on water, and each tile it climbs. */
const BRIDGE = 2;
const CAUSEWAY = 12;
const CLIMB = 7;
/** What it costs to leave a network from a slope or a bridge, which hold no junction. */
const SPUR = 6;
const TURN = 1.5;
/** What each contradiction a cell has seen adds, so links keep off ground that won't solve. */
const GRIEF = 0.5;
/** Networks of this many cells or fewer are cleared away rather than joined. */
const TINY = 3;
/** Cells around a link that solve again, so the ground can make way for it. */
const LINK_MARGIN = 1;
/** The longest way back from a meeting to its network, in cells. */
const LONGEST = LARGEST * 2;

/** Costs are compared in steps this fine, in the bits a cell's index and side leave. */
const COST_STEPS = 4;
const PLACE_BITS = 17;
const DEAREST = 2 ** (32 - PLACE_BITS) - 2;
const PLACE_MASK = (1 << PLACE_BITS) - 1;
/** How many cells of river in a row a bridge to one of your tiles may cross. */
const RIVER_SPAN = 4;

/** Marks a cell whose roads change. */
const CHANGED = 1 << 4;
/** Marks a cell whose tile you chose. Roads end there and leave it as it is, if they can. */
const KEPT = 1 << 5;
/** Marks a cell of a town with no road this near, where a street may start. */
const BARE = 1 << 6;
const SERVED = 2;
/** What a link pays to change one. */
const MEDDLING = 40;

const Reach = d.struct({
  cost: d.f32,
  /** The network that reaches the cell most cheaply, or `NONE`. */
  owner: d.u32,
  /** The side it comes from, or `SIDES` at the network itself. */
  back: d.u32,
});

/** Which of the bare cells goes first. */
const turnOf = (cell: d.v2i) => {
  'use gpu';
  randf.seed2(d.vec2f(cell) + 0.29);
  return randf.sample();
};

const keptIn = (wants: number) => {
  'use gpu';
  return (wants & KEPT) !== 0;
};

export function createLinks(root: TgpuRoot, grid: Grid, wave: Collapse, land: Ground, plan: Plan) {
  const shared = (name: string) =>
    root
      .createBuffer(d.arrayOf(d.atomic(d.u32), CELLS))
      .$usage('storage')
      .$name(name);
  const parentsBuffer = shared('link parents');
  const sizesBuffer = shared('link sizes');
  const bestBuffer = shared('link bests');
  const wantsBuffer = shared('link wants');
  const parents = parentsBuffer.as('mutable');
  const sizes = sizesBuffer.as('mutable');
  const best = bestBuffer.as('mutable');
  const wants = wantsBuffer.as('mutable');
  const planned = plan.as('mutable');
  /** 1 while streets may start in the bare parts of a town. */
  const seeds = root.createUniform(d.u32);
  const counts = counters.create(root, ['networks', 'pruned'], { per: 'frame', hz: 1000 });

  const { cells } = wave;
  const { cellAt, indexOf, inside, kernel } = grid;
  const { sites } = land;

  const sidesAt = (i: number) => {
    'use gpu';
    return roadsOf(wave.heldBy(i));
  };
  /** The sides a river crosses. A road only bridges it straight over. */
  const riverAt = (i: number) => {
    'use gpu';
    return riversOf(wave.heldBy(i));
  };

  const rootOf = (i: number) => {
    'use gpu';
    let at = d.u32(i);
    for (let k = d.u32(0); k < CELLS; k++) {
      const up = std.atomicLoad(parents.$[at]);
      if (up === at) break;
      at = up;
    }
    return at;
  };

  /** Puts two networks under the lower of their roots, whatever other threads join meanwhile. */
  const unite = (a: number, b: number) => {
    'use gpu';
    let high = d.u32(a);
    let low = d.u32(b);
    for (let k = d.u32(0); k < CELLS; k++) {
      high = rootOf(high);
      low = rootOf(low);
      if (high === low) return;
      if (high < low) {
        const swapped = high;
        high = low;
        low = swapped;
      }
      const was = std.atomicMin(parents.$[high], low);
      if (was === high) return;
      high = was;
    }
  };

  /** Whether a cell lies in a town that has just been painted, with no road near it. */
  const bareAt = (i: number) => {
    'use gpu';
    const asked = planned.$[i] & d.u32(REPAINTED);
    if (seeds.$ === 0 || asked === 0 || (sites.$[i].kind & TOWN) === 0 || riverAt(i) !== 0) {
      return false;
    }
    for (let y = -SERVED; y <= SERVED; y++) {
      for (let x = -SERVED; x <= SERVED; x++) {
        const beside = cellAt(i) + d.vec2i(x, y);
        if (inside(beside) && sidesAt(indexOf(beside)) !== 0) return false;
      }
    }
    return true;
  };

  const gather = kernel('gather roads', (i) => {
    'use gpu';
    std.atomicStore(sizes.$[i], 0);
    std.atomicStore(best.$[i], NONE);
    const kept = std.select(d.u32(0), KEPT, (planned.$[i] & d.u32(CHOSEN)) !== 0);
    const bare = std.select(d.u32(0), BARE, bareAt(i));
    std.atomicStore(wants.$[i], sidesAt(i) | kept | bare);
  });

  /**
   * Takes away the last cell of every road that ends in the country. A bridge goes with the end
   * behind it, as it can't lead to one side only, so an end stays where one of your tiles needs it.
   */
  const prune = kernel('prune roads', (i) => {
    'use gpu';
    const wanted = std.atomicLoad(wants.$[i]);
    const sides = wanted & ROADS;
    if (std.countOneBits(sides) !== 1 || keptIn(wanted)) return;
    const ends = (sites.$[i].kind & TOWN) !== 0 || (planned.$[i] & WILD) !== 0;
    if (ends && riverAt(i) === 0) return;
    const side = std.firstTrailingBit(sides);
    const beside = cellAt(i) + STEPS.$[side];
    let next = d.vec2i(beside);
    for (let k = d.u32(0); k < RIVER_SPAN; k++) {
      if (!inside(next)) break;
      if (keptIn(std.atomicLoad(wants.$[indexOf(next)]))) return;
      if (riverAt(indexOf(next)) === 0) break;
      next += STEPS.$[side];
    }
    std.atomicStore(wants.$[i], CHANGED);
    if (!inside(beside)) return;
    std.atomicAnd(wants.$[indexOf(beside)], ~bitOf(opposite(side)));
    std.atomicOr(wants.$[indexOf(beside)], CHANGED);
  });

  /** Whether a street starts at a cell, which is the first of the bare ones around it. */
  const leads = (i: number, wanted: number) => {
    'use gpu';
    if ((wanted & BARE) === 0) return false;
    const at = cellAt(i);
    const turn = turnOf(at);
    for (let y = -SERVED; y <= SERVED; y++) {
      for (let x = -SERVED; x <= SERVED; x++) {
        const beside = at + d.vec2i(x, y);
        if (!inside(beside) || (x === 0 && y === 0)) continue;
        const bare = (std.atomicLoad(wants.$[indexOf(beside)]) & BARE) !== 0;
        if (bare && turnOf(beside) > turn) return false;
      }
    }
    return true;
  };

  const start = kernel('start links', (i) => {
    'use gpu';
    const wanted = std.atomicLoad(wants.$[i]);
    std.atomicStore(
      parents.$[i],
      std.select(d.u32(NONE), i, (wanted & ROADS) !== 0 || leads(i, wanted)),
    );
  });

  const unify = kernel('unite roads', (i) => {
    'use gpu';
    const wanted = std.atomicLoad(wants.$[i]);
    const at = cellAt(i);
    for (let side = d.u32(1); side <= 2; side++) {
      const beside = at + STEPS.$[side];
      if (crosses(wanted, side) && inside(beside)) unite(i, indexOf(beside));
    }
  });

  const flatten = kernel('label roads', (i) => {
    'use gpu';
    if (std.atomicLoad(parents.$[i]) === NONE) return;
    const label = rootOf(i);
    std.atomicStore(parents.$[i], label);
    // One with a tile of yours on it is never too small to keep, nor is the start of a street
    const stays = (std.atomicLoad(wants.$[i]) & d.u32(KEPT | BARE)) !== 0;
    std.atomicAdd(sizes.$[label], std.select(d.u32(1), TINY + 1, stays));
  });

  const reaches = grid.pair('link reach', Reach);
  const { layout } = reaches;

  const seed = kernel('seed links', (i) => {
    'use gpu';
    if ((std.atomicLoad(wants.$[i]) & CHANGED) !== 0) counts.add.pruned(1);
    const label = std.atomicLoad(parents.$[i]);
    const reach = Reach({ cost: 1e9, owner: NONE, back: SIDES });
    if (label !== NONE) {
      const tiny = std.atomicLoad(sizes.$[label]) <= TINY;
      if (tiny) {
        std.atomicStore(wants.$[i], CHANGED);
        if (label === i) counts.add.pruned(1);
      } else {
        if (label === i) counts.add.networks(1);
        const kept = keptIn(std.atomicLoad(wants.$[i]));
        const spurs = riverAt(i) !== 0;
        reach.cost = std.select(d.f32(0), SPUR, spurs) + std.select(d.f32(0), MEDDLING, kept);
        reach.owner = label;
      }
    }
    layout.$.after[i] = Reach(reach);
  });

  const flood = kernel('flood links', (i) => {
    'use gpu';
    const here = Reach(layout.$.before[i]);
    const at = cellAt(i);
    if (here.back !== SIDES || here.owner === NONE) {
      const trouble = d.f32(std.min(cells.$[i].trouble, 16));
      const river = riverAt(i);
      const level = sites.$[i].level;
      const wet = std.select(d.f32(0), CAUSEWAY, (sites.$[i].kind & WET) !== 0);
      const over = std.select(d.f32(0), BRIDGE, river !== 0);
      const kept = std.select(d.f32(0), MEDDLING, keptIn(std.atomicLoad(wants.$[i])));
      const toll = 1 + trouble * GRIEF + wet + over + kept;
      const straight = river === 0 || river === 5 || river === 10;
      for (let side = d.u32(0); side < SIDES; side++) {
        const beside = at + STEPS.$[side];
        if (!inside(beside)) continue;
        const next = Reach(layout.$.before[indexOf(beside)]);
        if (next.owner === NONE) continue;
        const bends = next.back !== SIDES && next.back !== side;
        // A bridge only goes straight over a straight river
        if (!straight || crosses(river, side)) continue;
        if (bends && riverAt(indexOf(beside)) !== 0) continue;
        const climb = std.abs(sites.$[indexOf(beside)].level - level) * CLIMB;
        const cost = next.cost + toll + climb + std.select(0, TURN, bends);
        if (cost < here.cost) {
          here.cost = cost;
          here.owner = next.owner;
          here.back = side;
        }
      }
    }
    layout.$.after[i] = Reach(here);
  });

  /** Whether a link can leave a cell by `side`, which over a river is straight ahead. */
  const meets = (i: number, reach: d.Infer<typeof Reach>, side: number) => {
    'use gpu';
    if (riverAt(i) === 0) return true;
    if (reach.back === SIDES) return false;
    return (reach.back ^ side) === 2;
  };

  const choose = kernel('choose links', (i) => {
    'use gpu';
    const here = Reach(layout.$.before[i]);
    if (here.owner === NONE) return;
    const at = cellAt(i);
    for (let side = d.u32(1); side <= 2; side++) {
      const beside = at + STEPS.$[side];
      if (!inside(beside)) continue;
      const there = Reach(layout.$.before[indexOf(beside)]);
      if (there.owner === NONE || there.owner === here.owner) continue;
      if (!meets(i, here, side) || !meets(indexOf(beside), there, opposite(side))) continue;
      const cost = d.u32(std.min((here.cost + there.cost) * COST_STEPS, DEAREST));
      const key = (cost << PLACE_BITS) | (i << 1) | (side - 1);
      std.atomicMin(best.$[here.owner], key);
      std.atomicMin(best.$[there.owner], key);
    }
  });

  /** Asks for a road from a cell back to the network that reached it. */
  const build = (from: number) => {
    'use gpu';
    let i = d.u32(from);
    for (let k = d.u32(0); k < LONGEST; k++) {
      const side = layout.$.before[i].back;
      if (side === SIDES) return;
      std.atomicOr(wants.$[i], CHANGED | bitOf(side));
      i = indexOf(cellAt(i) + STEPS.$[side]);
      std.atomicOr(wants.$[i], CHANGED | bitOf(opposite(side)));
    }
  };

  const pick = kernel('build links', (i) => {
    'use gpu';
    const key = std.atomicLoad(best.$[i]);
    if (key === NONE) return;
    const a = (key & d.u32(PLACE_MASK)) >>> 1;
    const side = (key & 1) + 1;
    const b = indexOf(cellAt(a) + STEPS.$[side]);
    std.atomicOr(wants.$[a], CHANGED | bitOf(side));
    std.atomicOr(wants.$[b], CHANGED | bitOf(opposite(side)));
    build(a);
    build(b);
  });

  const apply = kernel('plan links', (i) => {
    'use gpu';
    const at = cellAt(i);
    let asked = (std.atomicLoad(wants.$[i]) & ROADS) | PINNED;
    for (let y = -LINK_MARGIN; y <= LINK_MARGIN; y++) {
      for (let x = -LINK_MARGIN; x <= LINK_MARGIN; x++) {
        const beside = at + d.vec2i(x, y);
        if (!inside(beside)) continue;
        if ((std.atomicLoad(wants.$[indexOf(beside)]) & CHANGED) !== 0) asked = asked | RENEW;
      }
    }
    planned.$[i] = asked | (planned.$[i] & d.u32(CHOSEN | WILD));
  });

  return {
    /** How many networks the last `measure` found. */
    counts,

    initAsync: () =>
      pipelines.compile([gather, prune, start, unify, flatten, seed, flood, choose, pick, apply]),

    /**
     * Prunes the roads of a settled map, finds its networks and starts their floods. With `streets`,
     * the bare parts of a town that has just been painted count as networks, for links to reach.
     */
    measure(pass: TgpuComputePass, size: number, streets: boolean) {
      seeds.write(streets ? 1 : 0);
      gather.run(pass);
      for (let k = 0; k < size; k++) prune.run(pass);
      for (const each of [start, unify, flatten]) each.run(pass);
      reaches.start(pass);
      seed.run(pass);
    },

    /** Floods `passes` cells farther. */
    flood(pass: TgpuComputePass, passes: number) {
      for (let k = 0; k < passes; k++) {
        reaches.bind(pass);
        flood.run(pass);
        reaches.swap();
      }
    },

    /** Plans the cheapest link of every network, for the wave to solve. */
    link(pass: TgpuComputePass) {
      reaches.bind(pass);
      for (const each of [choose, pick, apply]) each.run(pass);
    },

    destroy() {
      const buffers = [parentsBuffer, sizesBuffer, bestBuffer, wantsBuffer];
      for (const made of [...buffers, reaches, counts]) made.destroy();
    },
  };
}
