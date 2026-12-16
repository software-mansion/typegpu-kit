// Makes the roads one network: prunes country dead ends, labels connected networks with union-find,
// floods costs outwards from every network, and plans the cheapest links to join them all

import { counters, pipelines } from '@typegpu/kit';
import { d, std, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import type { Collapse } from './collapse.ts';
import { CELLS, crosses, LARGEST, NONE, STEPS, type Grid } from './grid.ts';
import { TOWN, WET, type Ground } from './land.ts';
import { CHOSEN, PINNED, RENEW, ROADS, WILD, type Plan } from './plan.ts';
import { riversOf, roadsOf, SIDES } from './rules.ts';

const CHANGED = 1 << 4;
const KEPT = 1 << 5;

const Reach = d.struct({ cost: d.f32, owner: d.u32, back: d.u32 });

export function createLinks(root: TgpuRoot, grid: Grid, wave: Collapse, land: Ground, plan: Plan) {
  const shared = (name: string) =>
    root
      .createBuffer(d.arrayOf(d.atomic(d.u32), CELLS))
      .$usage('storage')
      .$name(name);
  const parentsBuffer = shared('link parents');
  const bestBuffer = shared('link bests');
  const wantsBuffer = shared('link wants');
  const parents = parentsBuffer.as('mutable');
  const best = bestBuffer.as('mutable');
  const wants = wantsBuffer.as('mutable');
  const planned = plan.as('mutable');
  const counts = counters.create(root, ['networks', 'pruned'], { per: 'frame', hz: 1000 });
  const reaches = grid.pair('link reach', Reach);
  const { layout } = reaches;
  const { cells } = wave;
  const { cellAt, indexOf, inside, kernel } = grid;
  const { sites } = land;

  const rootOf = (i: number) => {
    'use gpu';
    let at = d.u32(i);
    for (let up = std.atomicLoad(parents.$[at]); up !== at; up = std.atomicLoad(parents.$[at])) {
      at = up;
    }
    return at;
  };

  const gather = kernel('gather roads', (i) => {
    'use gpu';
    std.atomicStore(best.$[i], NONE);
    const kept = std.select(d.u32(0), KEPT, (planned.$[i] & d.u32(CHOSEN)) !== 0);
    std.atomicStore(wants.$[i], roadsOf(wave.heldBy(i)) | kept);
  });

  const prune = kernel('prune roads', (i) => {
    'use gpu';
    const wanted = std.atomicLoad(wants.$[i]);
    const sides = wanted & ROADS;
    if (std.countOneBits(sides) !== 1 || (wanted & KEPT) !== 0) return;
    const ends = (sites.$[i].kind & TOWN) !== 0 || (planned.$[i] & WILD) !== 0;
    if (ends && riversOf(wave.heldBy(i)) === 0) return;
    const side = std.firstTrailingBit(sides);
    const beside = cellAt(i) + STEPS.$[side];
    let next = d.vec2i(beside);
    for (let k = d.u32(0); k < 4; k++) {
      if (!inside(next)) break;
      const j = indexOf(next);
      if ((std.atomicLoad(wants.$[j]) & KEPT) !== 0) return;
      if (riversOf(wave.heldBy(j)) === 0) break;
      next += STEPS.$[side];
    }
    std.atomicStore(wants.$[i], CHANGED);
    if (!inside(beside)) return;
    const nb = indexOf(beside);
    std.atomicAnd(wants.$[nb], ~(d.u32(1) << (side ^ 2)));
    std.atomicOr(wants.$[nb], CHANGED);
  });

  const start = kernel('start links', (i) => {
    'use gpu';
    const road = (std.atomicLoad(wants.$[i]) & ROADS) !== 0;
    std.atomicStore(parents.$[i], std.select(d.u32(NONE), i, road));
  });

  const unify = kernel('unite roads', (i) => {
    'use gpu';
    const w = std.atomicLoad(wants.$[i]);
    const at = cellAt(i);
    for (let s = d.u32(1); s <= 2; s++) {
      const p = at + STEPS.$[s];
      if (!crosses(w, s) || !inside(p)) continue;
      let a = rootOf(i);
      let b = rootOf(indexOf(p));
      while (a !== b) {
        const hi = std.max(a, b);
        const lo = std.min(a, b);
        const was = std.atomicMin(parents.$[hi], lo);
        if (was === hi) break;
        a = rootOf(was);
        b = rootOf(lo);
      }
    }
  });

  const seed = kernel('seed links', (i) => {
    'use gpu';
    const w = std.atomicLoad(wants.$[i]);
    if ((w & CHANGED) !== 0) counts.add.pruned(1);
    let cost = d.f32(1e9);
    let owner = d.u32(NONE);
    if (std.atomicLoad(parents.$[i]) !== NONE) {
      owner = rootOf(i);
      if (owner === i) counts.add.networks(1);
      const spur = std.select(d.f32(0), 6, riversOf(wave.heldBy(i)) !== 0);
      cost = spur + std.select(d.f32(0), 40, (w & KEPT) !== 0);
    }
    layout.$.after[i] = Reach({ cost, owner, back: SIDES });
  });

  const flood = kernel('flood links', (i) => {
    'use gpu';
    const here = Reach(layout.$.before[i]);
    const river = riversOf(wave.heldBy(i));
    const straight = river === 0 || river === 5 || river === 10;
    if (straight && (here.back !== SIDES || here.owner === NONE)) {
      const at = cellAt(i);
      const site = sites.$[i];
      let toll = 1 + d.f32(std.min(cells.$[i].trouble, 16)) * 0.5;
      if ((site.kind & WET) !== 0) toll += 12;
      if (river !== 0) toll += 2;
      if ((std.atomicLoad(wants.$[i]) & KEPT) !== 0) toll += 40;
      for (let s = d.u32(0); s < SIDES; s++) {
        const p = at + STEPS.$[s];
        if (!inside(p) || crosses(river, s)) continue;
        const j = indexOf(p);
        const next = layout.$.before[j];
        if (next.owner === NONE) continue;
        const bends = next.back !== SIDES && next.back !== s;
        if (bends && riversOf(wave.heldBy(j)) !== 0) continue;
        const climb = std.abs(sites.$[j].level - site.level) * 7;
        const cost = next.cost + toll + climb + std.select(0, 1.5, bends);
        if (cost < here.cost) {
          here.cost = cost;
          here.owner = next.owner;
          here.back = s;
        }
      }
    }
    layout.$.after[i] = Reach(here);
  });

  const choose = kernel('choose links', (i) => {
    'use gpu';
    const here = layout.$.before[i];
    if (here.owner === NONE) return;
    const at = cellAt(i);
    const r0 = riversOf(wave.heldBy(i));
    for (let s = d.u32(1); s <= 2; s++) {
      const p = at + STEPS.$[s];
      if (!inside(p)) continue;
      const j = indexOf(p);
      const there = layout.$.before[j];
      if (there.owner === NONE || there.owner === here.owner) continue;
      if (r0 !== 0 && (here.back === SIDES || (here.back ^ s) !== 2)) continue;
      const r1 = riversOf(wave.heldBy(j));
      if (r1 !== 0 && (there.back === SIDES || (there.back ^ (s ^ 2)) !== 2)) continue;
      const cost = d.u32(std.min((here.cost + there.cost) * 4, 32766));
      const key = (cost << 17) | (i << 1) | (s - 1);
      std.atomicMin(best.$[here.owner], key);
      std.atomicMin(best.$[there.owner], key);
    }
  });

  const pick = kernel('build links', (i) => {
    'use gpu';
    const key = std.atomicLoad(best.$[i]);
    if (key === NONE) return;
    const a = (key & d.u32((1 << 17) - 1)) >>> 1;
    const side = (key & 1) + 1;
    const b = indexOf(cellAt(a) + STEPS.$[side]);
    std.atomicOr(wants.$[a], CHANGED | (d.u32(1) << side));
    std.atomicOr(wants.$[b], CHANGED | (d.u32(1) << (side ^ 2)));
    for (let end = d.u32(0); end < 2; end++) {
      let c = std.select(a, b, end === 1);
      for (let k = d.u32(0); k < LARGEST * 2; k++) {
        const s = layout.$.before[c].back;
        if (s === SIDES) break;
        std.atomicOr(wants.$[c], CHANGED | (d.u32(1) << s));
        c = indexOf(cellAt(c) + STEPS.$[s]);
        std.atomicOr(wants.$[c], CHANGED | (d.u32(1) << (s ^ 2)));
      }
    }
  });

  const apply = kernel('plan links', (i) => {
    'use gpu';
    const w = std.atomicLoad(wants.$[i]);
    const renew = std.select(d.u32(0), RENEW, (w & CHANGED) !== 0);
    planned.$[i] = (w & ROADS) | PINNED | renew | (planned.$[i] & d.u32(CHOSEN | WILD));
  });

  return {
    counts,

    initAsync: () =>
      pipelines.compile([gather, prune, start, unify, seed, flood, choose, pick, apply]),

    measure(pass: TgpuComputePass, size: number) {
      gather.run(pass);
      for (let k = 0; k < size; k++) prune.run(pass);
      start.run(pass);
      unify.run(pass);
      reaches.start(pass);
      seed.run(pass);
    },

    flood(pass: TgpuComputePass, passes: number) {
      for (let k = 0; k < passes; k++) {
        reaches.bind(pass);
        flood.run(pass);
        reaches.swap();
      }
    },

    link(pass: TgpuComputePass) {
      reaches.bind(pass);
      for (const each of [choose, pick, apply]) each.run(pass);
    },

    destroy() {
      for (const made of [parentsBuffer, bestBuffer, wantsBuffer, reaches, counts]) made.destroy();
    },
  };
}
