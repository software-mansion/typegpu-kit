// Makes the roads one network: prunes country dead ends, seeds bare town blocks, labels networks,
// floods costs outwards from each, and plans the cheapest links to join them all

import { pipelines, readback } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import { d, std, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import type { Collapse } from './collapse.ts';
import { CELLS, crosses, LARGEST, NONE, STEPS, type Grid } from './grid.ts';
import { TOWN, WET, type Ground } from './land.ts';
import { CHOSEN, PINNED, RENEW, REPAINTED, ROADS, WILD, type Plan } from './plan.ts';
import { roadsOf, SIDES } from './rules.ts';

const CHANGED = 1 << 4;
const KEPT = 1 << 5;
const BARE = 1 << 6;
const SERVED = 2;
const Reach = d.struct({ cost: d.f32, owner: d.u32, back: d.u32 });

const turnOf = (cell: d.v2i) => {
  'use gpu';
  randf.seed2(d.vec2f(cell) + 0.29);
  return randf.sample();
};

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
  const seeds = root.createUniform(d.u32);
  const counts = readback.counters(root, ['networks', 'pruned'], { per: 'frame', hz: 1000 });
  const reaches = grid.pair('link reach', Reach);
  const { layout } = reaches;
  const { cellAt, indexOf, inside, kernel } = grid;
  const { sites } = land;

  const bareAt = (i: number) => {
    'use gpu';
    if (
      seeds.$ === 0 ||
      (planned.$[i] & REPAINTED) === 0 ||
      (sites.$[i].kind & TOWN) === 0 ||
      sites.$[i].rivers !== 0
    ) {
      return false;
    }
    const at = cellAt(i);
    for (let y = d.i32(-SERVED); y <= SERVED; y++) {
      for (let x = d.i32(-SERVED); x <= SERVED; x++) {
        const p = at + d.vec2i(x, y);
        if (inside(p) && roadsOf(wave.heldBy(indexOf(p))) !== 0) return false;
      }
    }
    return true;
  };

  const leads = (i: number, w: number) => {
    'use gpu';
    if ((w & BARE) === 0) return false;
    const at = cellAt(i);
    const turn = turnOf(at);
    for (let y = d.i32(-SERVED); y <= SERVED; y++) {
      for (let x = d.i32(-SERVED); x <= SERVED; x++) {
        const p = at + d.vec2i(x, y);
        if (!inside(p) || (x === 0 && y === 0)) continue;
        const j = indexOf(p);
        if ((std.atomicLoad(wants.$[j]) & BARE) !== 0) {
          const other = turnOf(p);
          if (other > turn || (other === turn && j < i)) return false;
        }
      }
    }
    return true;
  };

  const rootOf = (i: number) => {
    'use gpu';
    let at = d.u32(i);
    while (std.atomicLoad(parents.$[at]) !== at) at = std.atomicLoad(parents.$[at]);
    return at;
  };

  const step = (u: number, s: number) => {
    'use gpu';
    std.atomicOr(wants.$[u], CHANGED | (d.u32(1) << s));
    const v = indexOf(cellAt(u) + STEPS.$[s]);
    std.atomicOr(wants.$[v], CHANGED | (d.u32(1) << (s ^ 2)));
    return v;
  };

  const gather = kernel('gather roads', (i) => {
    'use gpu';
    std.atomicStore(parents.$[i], i);
    std.atomicStore(best.$[i], NONE);
    const kept = d.u32((planned.$[i] & d.u32(CHOSEN)) !== 0) * KEPT;
    const bare = d.u32(bareAt(i)) * BARE;
    std.atomicStore(wants.$[i], roadsOf(wave.heldBy(i)) | kept | bare);
  });

  const prune = kernel('prune roads', (i) => {
    'use gpu';
    const w = std.atomicLoad(wants.$[i]);
    const sides = w & ROADS;
    if (std.countOneBits(sides) !== 1 || (w & KEPT) !== 0) return;
    if (((sites.$[i].kind & TOWN) !== 0 || (planned.$[i] & WILD) !== 0) && sites.$[i].rivers === 0)
      return;
    const side = std.firstTrailingBit(sides);
    const beside = cellAt(i) + STEPS.$[side];
    let next = d.vec2i(beside);
    for (let k = d.u32(0); k < 4 && inside(next); k++) {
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
    if ((w & ROADS) !== 0 || leads(i, w)) {
      owner = rootOf(i);
      if (owner === i) counts.add.networks(1);
      cost = d.f32(sites.$[i].rivers !== 0) * 6 + d.f32((w & KEPT) !== 0) * 40;
    }
    layout.$.after[i] = Reach({ cost, owner, back: SIDES });
  });

  const flood = kernel('flood links', (i) => {
    'use gpu';
    let here = Reach(layout.$.before[i]);
    const site = sites.$[i];
    const r = site.rivers;
    if ((r !== 0 && r !== 5 && r !== 10) || (here.back === SIDES && here.owner !== NONE)) {
      layout.$.after[i] = Reach(here);
      return;
    }
    const at = cellAt(i);
    const toll =
      1 +
      d.f32(std.min(wave.cells.$[i].trouble, 16)) * 0.5 +
      d.f32((site.kind & WET) !== 0) * 12 +
      d.f32(r !== 0) * 2 +
      d.f32((std.atomicLoad(wants.$[i]) & KEPT) !== 0) * 40;
    for (let s = d.u32(0); s < SIDES; s++) {
      const p = at + STEPS.$[s];
      if (!inside(p)) continue;
      const j = indexOf(p);
      const next = layout.$.before[j];
      if (next.owner === NONE || crosses(r | sites.$[j].rivers, s)) continue;
      const bends = next.back !== SIDES && next.back !== s;
      const cost =
        next.cost + toll + std.abs(sites.$[j].level - site.level) * 7 + d.f32(bends) * 1.5;
      if (cost < here.cost) here = Reach({ cost, owner: next.owner, back: s });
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
      const r1 = sites.$[j].rivers;
      if ((r0 !== 0 && (here.back ^ s) !== 2) || (r1 !== 0 && (there.back ^ (s ^ 2)) !== 2))
        continue;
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
    const b = step(a, (key & 1) + 1);
    for (let end = d.u32(0); end < 2; end++) {
      let c = std.select(a, b, end === 1);
      for (let k = d.u32(0); k < LARGEST * 2 && layout.$.before[c].back < SIDES; k++) {
        c = step(c, layout.$.before[c].back);
      }
    }
  });

  const apply = kernel('plan links', (i) => {
    'use gpu';
    const w = std.atomicLoad(wants.$[i]);
    const renew = d.u32((w & CHANGED) !== 0) * RENEW;
    planned.$[i] = (w & ROADS) | PINNED | renew | (planned.$[i] & d.u32(CHOSEN | WILD));
  });

  return {
    counts,
    initAsync: () => pipelines.compile([gather, prune, unify, seed, flood, choose, pick, apply]),
    measure(pass: TgpuComputePass, size: number, streets: boolean) {
      seeds.write(streets ? 1 : 0);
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
