// Hydrological survey: Planchon-Darboux depression fill, downhill flow accumulation and sites

import { pipelines } from '@typegpu/kit';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { CELLS, LARGEST, STEPS, type Grid } from './grid.ts';
import { Land, SEA, Site, STEEP, TOWN, WET, type Ground } from './land.ts';
import { RENEW, type Plan } from './plan.ts';
import { SIDES } from './rules.ts';

const RIVER = 70 * 16;
const DROWNED = 8;

export function createSurvey(root: TgpuRoot, grid: Grid, land: Ground, plan: Plan) {
  const { inside, indexOf, cellAt, kernel } = grid;
  const downsBuffer = root.createBuffer(d.arrayOf(d.u32, CELLS)).$usage('storage').$name('downs');
  const sumsBuffer = root
    .createBuffer(d.arrayOf(d.atomic(d.u32), CELLS))
    .$usage('storage')
    .$name('rain sums');
  const water = grid.pair('water level', d.f32);
  const Flood = water.layout;
  const ground = land.land;
  const downs = downsBuffer.as('mutable');
  const sums = sumsBuffer.as('mutable');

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
    for (const s of tgpu.unroll(std.range(4))) {
      const p = at + STEPS.$[s];
      if (inside(p)) lowest = std.min(lowest, Flood.$.before[indexOf(p)]);
    }
    Flood.$.after[i] = std.min(Flood.$.before[i], std.max(ground.$[i].height, lowest + 2e-4));
  });

  const drain = kernel('drain', (i) => {
    'use gpu';
    const at = cellAt(i);
    const level = Flood.$.before[i];
    let lowest = level;
    let way = d.u32(SIDES);
    for (const s of tgpu.unroll(std.range(4))) {
      const p = at + STEPS.$[s];
      if (inside(p)) {
        const h = Flood.$.before[indexOf(p)];
        if (h < lowest) {
          lowest = h;
          way = s;
        }
      }
    }
    downs.$[i] = way | std.select(d.u32(0), DROWNED, level - ground.$[i].height > 0.12);
    std.atomicStore(sums.$[i], 0);
  });

  // Walk downhill from each cell, accumulating elevation-driven rainfall along its path
  const flow = kernel('flow rain', (i) => {
    'use gpu';
    const rain = d.u32(8 + std.smoothstep(1.5, 5.5, ground.$[i].height) * 26);
    let p = cellAt(i);
    let cur = d.u32(i);
    for (let k = d.u32(0); k < LARGEST * 4; k++) {
      // Once a cell already exceeds RIVER, every cell downstream of it already does too
      if (std.atomicAdd(sums.$[cur], rain) > RIVER) break;
      const w = downs.$[cur] & 7;
      if (w >= SIDES) break;
      p += STEPS.$[w];
      cur = indexOf(p);
    }
  });

  const sites = land.sitesBuffer.as('mutable');
  const planned = plan.as('mutable');
  const survey = kernel('survey', (i) => {
    'use gpu';
    const at = cellAt(i);
    const here = Land(ground.$[i]);
    const was = Site(sites.$[i]);
    const level = Flood.$.before[i];
    const d0 = downs.$[i];
    const wet = (d0 & DROWNED) !== 0;
    const sum0 = std.atomicLoad(sums.$[i]);
    let way = d0 & 7;
    let steep = d.f32(0);
    let rivers = d.u32(0);
    for (const s of tgpu.unroll(std.range(4))) {
      const p = at + STEPS.$[s];
      if (!inside(p)) {
        if (way === SIDES && !wet && sum0 > RIVER) {
          rivers = rivers | d.u32(1 << s);
          way = d.u32(s);
        }
      } else {
        const j = indexOf(p);
        steep = std.max(steep, std.abs(Flood.$.before[j] - level));
        const d1 = downs.$[j];
        if ((d0 & d1 & DROWNED) === 0) {
          const out = way === d.u32(s) && sum0 > RIVER;
          const inn = (d1 & 7) === d.u32(s ^ 2) && std.atomicLoad(sums.$[j]) > RIVER;
          if (out || inn) rivers = rivers | d.u32(1 << s);
        }
      }
    }
    const fits = std.select(1 - std.smoothstep(0.3, 0.55, steep), d.f32(0), wet);
    const town = std.smoothstep(0.06, 0.24, here.town) * fits;
    const centre = std.smoothstep(0.2, 0.46, here.town) * fits;
    const farm =
      std.smoothstep(-0.16, -0.06, here.town) * (1 - std.smoothstep(0.02, 0.1, here.town)) * fits;
    let kind = std.select(d.u32(0), WET, wet);
    if (town > 0.42) kind = kind | TOWN;
    if (steep > 0.55) kind = kind | STEEP;
    const changed = kind !== was.kind || rivers !== was.rivers || here.stroke !== was.stroke;
    sites.$[i] = Site({ level, rivers, kind, town, centre, farm, steep, stroke: here.stroke });
    if (changed) planned.$[i] = RENEW;
  });

  return {
    initAsync: () => pipelines.compile([brim, sink, drain, flow, survey]),

    brim(pass: TgpuComputePass) {
      water.start(pass);
      brim.run(pass);
    },

    sink(pass: TgpuComputePass, passes: number) {
      for (let k = 0; k < passes; k++) {
        water.bind(pass);
        sink.run(pass);
        water.swap();
      }
    },

    survey(pass: TgpuComputePass) {
      water.bind(pass);
      for (const each of [drain, flow, survey]) each.run(pass);
    },

    destroy() {
      for (const made of [downsBuffer, sumsBuffer, water]) made.destroy();
    },
  };
}
