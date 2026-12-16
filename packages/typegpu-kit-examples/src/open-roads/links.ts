// Makes the roads one network: prunes country dead ends, labels connected networks with union-find,
// floods costs outwards from every network, and plans the cheapest links to join them all

import { counters, pipelines } from '@typegpu/kit';
import { d, std, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import type { Collapse } from './collapse.ts';
import { CELLS, crosses, LARGEST, NONE, STEPS, type Grid } from './grid.ts';
import { TOWN, WET, type Ground } from './land.ts';
import { CHOSEN, PINNED, RENEW, ROADS, WILD, type Plan } from './plan.ts';
import { roadsOf, SIDES } from './rules.ts';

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
  const { cellAt, indexOf, inside, kernel } = grid;
  const { sites } = land;

  const rootOf = (i: number) => {
    'use gpu';
    let at = d.u32(i);
    let up = std.atomicLoad(parents.$[at]);
    while (up !== at) {
      at = up;
      up = std.atomicLoad(parents.$[at]);
    }
    return at;
  };

  const mark = (u: number, s: number) => {
    'use gpu';
    std.atomicOr(wants.$[u], CHANGED | (d.u32(1) << s));
  };

  const gather = kernel('gather roads', (i) => {
    'use gpu';
    std.atomicStore(parents.$[i], i);
    std.atomicStore(best.$[i], NONE);
    const kept = std.select(d.u32(0), KEPT, (planned.$[i] & d.u32(CHOSEN)) !== 0);
    std.atomicStore(wants.$[i], roadsOf(wave.heldBy(i)) | kept);
  });

  const prune = kernel('prune roads', (i) => {
    'use gpu';
    const wanted = std.atomicLoad(wants.$[i]);
    const sides = wanted & ROADS;
    if (std.countOneBits(sides) !== 1 || (wanted & KEPT) !== 0) return;
    const keep = (sites.$[i].kind & TOWN) !== 0 || (planned.$[i] & WILD) !== 0;
    if (keep && sites.$[i].rivers === 0) return;
    const side = std.firstTrailingBit(sides);
    const beside = cellAt(i) + STEPS.$[side];
    let next = d.vec2i(beside);
    for (let k = d.u32(0); k < 4; k++) {
      if (!inside(next)) break;
      const j = indexOf(next);
      if ((std.atomicLoad(wants.$[j]) & KEPT) !== 0) return;
      if (sites.$[j].rivers === 0) break;
      next += STEPS.$[side];
    }
    std.atomicStore(wants.$[i], CHANGED);
    if (!inside(beside)) return;
    const nb = indexOf(beside);
    std.atomicAnd(wants.$[nb], ~(d.u32(1) << (side ^ 2)));
    std.atomicOr(wants.$[nb], CHANGED);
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
    if ((w & ROADS) !== 0) {
      owner = rootOf(i);
      if (owner === i) counts.add.networks(1);
      cost =
        std.select(d.f32(0), 6, sites.$[i].rivers !== 0) +
        std.select(d.f32(0), 40, (w & KEPT) !== 0);
    }
    layout.$.after[i] = Reach({ cost, owner, back: SIDES });
  });

  const flood = kernel('flood links', (i) => {
    'use gpu';
    let here = Reach(layout.$.before[i]);
    const site = sites.$[i];
    const river = site.rivers;
    const straight = river === 0 || river === 5 || river === 10;
    if (straight && (here.back !== SIDES || here.owner === NONE)) {
      const at = cellAt(i);
      const toll =
        1 +
        d.f32(std.min(wave.cells.$[i].trouble, 16)) * 0.5 +
        std.select(d.f32(0), 12, (site.kind & WET) !== 0) +
        std.select(d.f32(0), 2, river !== 0) +
        std.select(d.f32(0), 40, (std.atomicLoad(wants.$[i]) & KEPT) !== 0);
      for (let s = d.u32(0); s < SIDES; s++) {
        const p = at + STEPS.$[s];
        if (!inside(p)) continue;
        const j = indexOf(p);
        const next = layout.$.before[j];
        // Straight rivers (0/5/10) are symmetric under s^2, so (r0 | r1) blocks along-bank steps on both sides
        if (next.owner === NONE || crosses(river | sites.$[j].rivers, s)) continue;
        const bends = next.back !== SIDES && next.back !== s;
        const cost =
          next.cost + toll + std.abs(sites.$[j].level - site.level) * 7 + std.select(0, 1.5, bends);
        if (cost < here.cost) here = Reach({ cost, owner: next.owner, back: s });
      }
    }
    layout.$.after[i] = Reach(here);
  });

  const choose = kernel('choose links', (i) => {
    'use gpu';
    const here = layout.$.before[i];
    if (here.owner === NONE) return;
    const at = cellAt(i);
    const r0 = sites.$[i].rivers;
    for (let s = d.u32(1); s <= 2; s++) {
      const p = at + STEPS.$[s];
      if (!inside(p)) continue;
      const j = indexOf(p);
      const there = layout.$.before[j];
      if (there.owner === NONE || there.owner === here.owner) continue;
      // SIDES=4 has bit 2 set, so (back ^ s) === 2 guarantees straight bridge crossing and back !== SIDES
      if (r0 !== 0 && (here.back ^ s) !== 2) continue;
      const r1 = sites.$[j].rivers;
      if (r1 !== 0 && (there.back ^ (s ^ 2)) !== 2) continue;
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
    let c = (key & d.u32((1 << 17) - 1)) >>> 1;
    const side = (key & 1) + 1;
    const b = indexOf(cellAt(c) + STEPS.$[side]);
    mark(c, side);
    mark(b, side ^ 2);
    for (let end = d.u32(0); end < 2; end++) {
      if (end === 1) c = b;
      for (let k = d.u32(0); k < LARGEST * 2; k++) {
        const s = layout.$.before[c].back;
        if (s === SIDES) break;
        mark(c, s);
        c = indexOf(cellAt(c) + STEPS.$[s]);
        mark(c, s ^ 2);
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
    initAsync: () => pipelines.compile([gather, prune, unify, seed, flood, choose, pick, apply]),

    measure(pass: TgpuComputePass, size: number) {
      gather.run(pass);
      for (let k = 0; k < size; k++) prune.run(pass);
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
