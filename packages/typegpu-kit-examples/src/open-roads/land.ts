// The land under the tiles, which the pointer paints. Every cell keeps a height and a climate of its
// own, and a stroke makes something of them that depends on how near it has come

import { pipelines } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { Hit } from './aim.ts';
import { CELLS, STEPS, type Grid } from './grid.ts';
import { SIDES } from './rules.ts';

export const Climate = d.struct({
  towns: d.f32,
  water: d.f32,
  hills: d.f32,
  warmth: d.f32,
  woods: d.f32,
  clears: d.f32,
});

export const Land = d.struct({
  height: d.f32,
  town: d.f32,
  rain: d.f32,
  warmth: d.f32,
  woods: d.f32,
  stroke: d.u32,
});

const Found = d.struct({ land: Land, dry: d.f32, near: d.f32 });

export const Site = d.struct({
  level: d.f32,
  rivers: d.u32,
  kind: d.u32,
  town: d.f32,
  centre: d.f32,
  farm: d.f32,
  steep: d.f32,
  stroke: d.u32,
});

export const TOWN = 1;
export const FARM = 2;
export const WET = 4;
export const STEEP = 8;
export const FRESH = 16;

export const Brush = d.struct({
  radius: d.f32,
  seed: d.f32,
  stroke: d.u32,
  fresh: d.u32,
  reach: d.f32,
  middle: d.vec2f,
  ring: d.f32,
  frame: d.f32,
  varied: d.u32,
  climate: d.align(16, Climate),
});

export const SEA = 0;
const LEVELS = 96;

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
  const peakAt = (at: d.v2f, rough: number, least: number) => {
    'use gpu';
    const crest = std.saturate(1 - std.abs(noiseAt(at, 0.043, 77.1)) * 2.4);
    return std.mix(least, 8.1, crest * crest) + rough * 1.6;
  };

  const land = landBuffer.as('mutable');
  const found = foundBuffer.as('mutable');
  const even = grid.pair('levels', d.f32);
  const Levels = even.layout;

  const find = kernel('find land', (i) => {
    'use gpu';
    const here = Land(land.$[i]);
    const site = sites.$[i];
    const wet = (site.kind & WET) !== 0 && site.stroke === here.stroke;
    const dry = std.select(here.height, site.level + 0.3, wet);
    found.$[i] = Found({ land: here, dry, near: 0 });
    Levels.$.after[i] = dry;
  });

  const slide = kernel('level land', (i) => {
    'use gpu';
    const at = cellAt(i);
    const here = Levels.$.before[i];
    let slides = d.f32(0);
    for (let side = d.u32(0); side < SIDES; side++) {
      const beside = at + STEPS.$[side];
      if (!inside(beside)) continue;
      const rise = Levels.$.before[indexOf(beside)] - here;
      slides += std.sign(rise) * std.max(std.abs(rise) - 0.14, 0);
    }
    Levels.$.after[i] = here + slides * 0.24;
  });

  const aimed = aimBuffer.as('readonly');
  const paint = kernel('paint land', (i) => {
    'use gpu';
    const at = d.vec2f(cellAt(i)) + 0.5;
    let near = found.$[i].near;
    if (brush.$.reach > 0) {
      near = std.max(near, std.step(std.distance(at, brush.$.middle), brush.$.reach));
    } else if (aimed.$.on !== 0) {
      const along = aimed.$.now - aimed.$.before;
      const denom = std.max(std.dot(along, along), 1e-6);
      const t = std.saturate(std.dot(at - aimed.$.before, along) / denom);
      near = std.max(near, 1 - std.distance(at, aimed.$.before + along * t) / brush.$.radius);
    }
    if (near <= 0) return;
    found.$[i].near = near;

    const rough = noiseAt(at, 0.13, 41.3);
    const grain = noiseAt(at, 0.31, 73.9);
    if (brush.$.fresh !== 0) {
      const peaks = std.smoothstep(0.02, 0.5, noiseAt(at, 0.021, 57.9) * 1.5);
      const low = noiseAt(at, 0.016, 3.1) * 3.4 + noiseAt(at, 0.052, 19.7) * 1.3;
      const height = 1.1 + low + rough * 0.45 + grain * 0.14 + peaks * peakAt(at, rough, 1.6);
      const town =
        noiseAt(at, 0.05, 17.3) - peaks * 0.4 - std.smoothstep(3.5, 5, height) * 2 + 0.02;
      const warmth = noiseAt(at, 0.015, 91.7) * 1.5;
      const woods = noiseAt(at, 0.06, 113.9) * 2;
      const rain = 0.5 + peaks * 1.6;
      land.$[i] = Land({ height, town, rain, warmth, woods, stroke: brush.$.stroke });
      return;
    }

    let c = Climate(brush.$.climate);
    if (brush.$.varied !== 0) {
      const lie = noiseAt(at, 0.052, 131.1);
      const hills = std.smoothstep(0.2, 0.44, lie);
      const water = std.smoothstep(-0.28, -0.38, lie);
      const towns = std.clamp(noiseAt(at, 0.052, 157.7) * 5 + 1.25 - (hills + water) * 2, -1, 1);
      const warmth = std.clamp(noiseAt(at, 0.019, 171.3) * 1.5 + 0.08, -1, 1);
      const woods = std.clamp(noiseAt(at, 0.06, 193.9) * 3, -1, 1);
      c = Climate({ towns, water, hills: hills * 0.45, warmth, woods, clears: 0.75 });
    }
    const was = Land(found.$[i].land);
    const share = std.smoothstep(0, 0.45, near * (1 + rough + grain * 0.5));
    const clear = share * c.clears;
    const rim = std.select(aimed.$.rim, d.f32(SEA), brush.$.reach > 0);
    const graded = Levels.$.before[i];
    const fills = std.saturate(std.max(c.clears, std.max(c.towns, -c.water)));
    const levels = std.saturate(std.max(c.clears, std.max(c.towns, -c.hills)));
    let height = std.mix(was.height, found.$[i].dry, std.saturate(share * 2) * fills);
    height = std.mix(height, graded, share * levels);
    height = std.mix(height, rim + 0.3 + (graded - rim) * 0.15 + rough * 0.1, clear);
    if (c.hills > 0) {
      const grand = std.select(std.saturate(brush.$.radius / 15), 1, brush.$.reach > 0);
      const room = 1 - std.smoothstep(3, 9, was.height);
      height += peakAt(at, rough, 4.2) * c.hills * grand * room * std.smoothstep(0, 1, near);
    }
    if (c.water > 0) height = std.mix(height, std.min(height, rim - 2.2 - rough), share * c.water);
    let rain = std.mix(was.rain, 2.1, share * std.max(c.hills, 0));
    rain = std.mix(rain, std.select(d.f32(0.3), 1.5, c.water > 0), share * std.abs(c.water));
    const dense = std.mix(0.28, 0.42, near) + noiseAt(at, 0.05, 17.3) * (0.1 + near * 0.4);
    const tGoal = std.select(-0.45, dense, c.towns > 0);
    const town = std.mix(std.mix(was.town, -0.2, clear), tGoal, share * std.abs(c.towns));
    const wGoal = std.sign(c.warmth) * 1.2 + noiseAt(at, 0.015, 91.7) * 0.5;
    const fGoal = std.sign(c.woods) * 1.3 + noiseAt(at, 0.06, 113.9);
    const warmth = std.mix(was.warmth * (1 - clear), wGoal, share * std.abs(c.warmth));
    const woods = std.mix(was.woods * (1 - clear), fGoal, share * std.abs(c.woods));
    const fresh =
      std.abs(height - was.height) > 0.06 ||
      (std.abs(town - was.town) > 0.06 && std.max(town, was.town) > 0);
    const stroke = std.select(was.stroke, brush.$.stroke, fresh);
    land.$[i] = Land({ height, town, rain, warmth, woods, stroke });
  });

  const asFound = foundBuffer.as('readonly');
  const dryAt = (at: d.v2i) => {
    'use gpu';
    return asFound.$[indexOf(std.clamp(at, d.vec2i(0), d.vec2i(d.i32(grid.now.$.size) - 1)))].dry;
  };

  return {
    land: landBuffer.as('readonly'),
    sites,
    sitesBuffer,
    aim: aimBuffer,
    brush,
    dryAt,

    initAsync: () => pipelines.compile([find, slide, paint]),

    begin(pass: TgpuComputePass, levels: boolean) {
      even.start(pass);
      find.run(pass);
      for (let k = 0; k < (levels ? LEVELS : 0); k++) {
        even.bind(pass);
        slide.run(pass);
        even.swap();
      }
    },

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
