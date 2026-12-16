// What the land asks of its tiles. Water fills every hollow to its brim and runs down from there,
// so a ridge across a valley makes a lake, and the river finds another way out

import { pipelines } from '@typegpu/kit';
import { d, std, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { CELLS, NONE, STEPS, type Grid } from './grid.ts';
import { Land, SEA, Site, STEEP, TOWN, WET, type Ground } from './land.ts';
import { RENEW, REPAINTED, type Plan } from './plan.ts';
import { SIDES } from './rules.ts';

const DOUBLINGS = 11;
const RIVER = 70 * 16;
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
    for (let s = d.u32(0); s < SIDES; s++) {
      const p = at + STEPS.$[s];
      if (inside(p)) lowest = std.min(lowest, Flood.$.before[indexOf(p)]);
    }
    Flood.$.after[i] = std.min(Flood.$.before[i], std.max(ground.$[i].height, lowest + 2e-4));
  });

  const downs = downsBuffer.as('mutable');
  const sums = sumsBuffer.as('mutable');
  const gains = gainsBuffer.as('mutable');

  const drain = kernel('drain', (i) => {
    'use gpu';
    const at = cellAt(i);
    const level = Flood.$.before[i];
    let lowest = level;
    let way = d.u32(SIDES);
    let next = d.u32(NONE);
    for (let s = d.u32(0); s < SIDES; s++) {
      const p = at + STEPS.$[s];
      if (!inside(p)) continue;
      const j = indexOf(p);
      if (Flood.$.before[j] < lowest) {
        lowest = Flood.$.before[j];
        way = s;
        next = j;
      }
    }
    downs.$[i] = way | std.select(d.u32(0), DROWNED, level - ground.$[i].height > 0.08);
    sums.$[i] = d.u32(ground.$[i].rain * 16 + 0.5);
    Ways.$.after[i] = next;
  });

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
    Ways.$.after[i] = next === NONE ? d.u32(NONE) : Ways.$.before[next];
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
    let way = d0 & 7;
    let steep = d.f32(0);
    let rivers = d.u32(0);
    for (let s = d.u32(0); s < SIDES; s++) {
      const p = at + STEPS.$[s];
      if (!inside(p)) {
        if (way === SIDES && !wet && sums.$[i] > RIVER) {
          rivers = rivers | (d.u32(1) << s);
          way = s;
        }
        continue;
      }
      const j = indexOf(p);
      steep = std.max(steep, std.abs(Flood.$.before[j] - level));
      const d1 = downs.$[j];
      if ((d0 & d1 & DROWNED) !== 0) continue;
      const out = way === s && sums.$[i] > RIVER;
      const inn = (d1 & 7) === (s ^ 2) && sums.$[j] > RIVER;
      if (out || inn) rivers = rivers | (d.u32(1) << s);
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
    if (changed) planned.$[i] = d.u32(RENEW | REPAINTED);
    else planned.$[i] = planned.$[i] & ~d.u32(REPAINTED);
  });

  return {
    initAsync: () => pipelines.compile([brim, sink, drain, push, pull, survey]),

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
      ways.start(pass);
      drain.run(pass);
      for (let k = 0; k < DOUBLINGS; k++) {
        ways.bind(pass);
        push.run(pass);
        pull.run(pass);
        ways.swap();
      }
      survey.run(pass);
    },

    destroy() {
      for (const made of [downsBuffer, sumsBuffer, gainsBuffer, water, ways]) made.destroy();
    },
  };
}
