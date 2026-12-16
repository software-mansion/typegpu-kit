// The ground as it is drawn: eased corner heights, warmth, water level and Sobel slopes

import { pipelines } from '@typegpu/kit';
import { d, std, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { LARGEST, STEPS, type Grid } from './grid.ts';
import { WET, type Ground } from './land.ts';
import { roadsOf, SIDES } from './rules.ts';
import type { Display } from './shown.ts';

const CORNERS = (LARGEST + 1) * (LARGEST + 1);
export const EASES = 2.4;

export type Relief = ReturnType<typeof createRelief>;

export function createRelief(root: TgpuRoot, grid: Grid, land: Ground, display: Display) {
  /** Height, height a frame before, warmth and water level. */
  const corners = root.createBuffer(d.arrayOf(d.vec4f, CORNERS)).$usage('storage').$name('corners');
  const eased = root.createBuffer(d.arrayOf(d.vec4f, CORNERS)).$usage('storage').$name('eased');
  const slopes = root.createBuffer(d.arrayOf(d.vec2f, CORNERS)).$usage('storage').$name('slopes');
  const reading = corners.as('readonly');
  const leaning = slopes.as('readonly');
  const { shown } = display;

  const indexOf = (at: d.v2i) => {
    'use gpu';
    const c = std.clamp(at, d.vec2i(0), d.vec2i(d.i32(grid.now.$.size)));
    return d.u32(c.y) * (grid.now.$.size + 1) + d.u32(c.x);
  };
  const cornerAt = (at: d.v2i) => {
    'use gpu';
    return d.vec4f(reading.$[indexOf(at)]);
  };
  const surfaceIn = (cell: d.v2i, s: d.v2f) => {
    'use gpu';
    const a = std.mix(cornerAt(cell), cornerAt(cell + d.vec2i(1, 0)), s.x);
    const b = std.mix(cornerAt(cell + d.vec2i(0, 1)), cornerAt(cell + d.vec2i(1, 1)), s.x);
    return std.mix(a, b, s.y);
  };
  const surfaceAt = (world: d.v2f) => {
    'use gpu';
    const size = d.f32(grid.now.$.size);
    const at = std.clamp(grid.cellsAt(world), d.vec2f(0), d.vec2f(size));
    const cell = std.min(std.floor(at), d.vec2f(size - 1));
    return surfaceIn(d.vec2i(cell), at - cell);
  };
  const leanIn = (cell: d.v2i, s: d.v2f) => {
    'use gpu';
    const a = std.mix(leaning.$[indexOf(cell)], leaning.$[indexOf(cell + d.vec2i(1, 0))], s.x);
    const b = std.mix(
      leaning.$[indexOf(cell + d.vec2i(0, 1))],
      leaning.$[indexOf(cell + d.vec2i(1, 1))],
      s.x,
    );
    return std.mix(a, b, s.y);
  };
  const steepIn = (cell: d.v2i) => {
    'use gpu';
    return std.length(leanIn(cell, d.vec2f(0.5)));
  };

  const easing = eased.as('mutable');
  const settle = grid.kernel(
    'ease relief',
    (i) => {
      'use gpu';
      const along = grid.now.$.size + 1;
      const at = d.vec2i(d.i32(i % along), d.i32(std.intdiv(i, along)));
      const was = reading.$[i];
      let sum = d.vec3f();
      let graded = d.f32(0);
      let paved = false;
      let flows = false;
      let tide = d.f32(-1e6);
      let nearby = d.f32(-1e6);
      for (let y = -2; y <= 1; y++) {
        for (let x = -2; x <= 1; x++) {
          const cell = at + d.vec2i(x, y);
          if (!grid.inside(cell)) continue;
          const j = grid.indexOf(cell);
          const site = land.sites.$[j];
          const wet = (site.kind & WET) !== 0;
          if (wet) nearby = std.max(nearby, site.level);
          if (x < -1 || x > 0 || y < -1 || y > 0) continue;
          if (wet) tide = std.max(tide, site.level);
          const road = roadsOf(shown.$[j].next & 255) !== 0;
          const town = std.smoothstep(0.1, 0.5, shown.$[j].site.town) * 0.7;
          graded = std.max(graded, std.select(town, 0.86, road));
          paved = paved || road;
          flows = flows || site.rivers !== 0;
          const h = std.select(land.land.$[j].height, site.level, site.rivers !== 0 && !wet);
          sum += d.vec3f(h, land.land.$[j].warmth, 1);
        }
      }
      let around = d.f32(0);
      for (let s = d.u32(0); s < SIDES; s++) {
        const b = cornerAt(at + STEPS.$[s]);
        around += std.max(b.x, b.w) * 0.25;
      }
      let target = std.mix(sum.x / sum.z, around, graded);
      if (paved) target = std.max(target, tide + 0.16);
      else if (flows && tide > -1e5) target = std.min(target, tide - 0.24);
      let level = target - 0.6;
      if (tide > -1e5) level = tide;
      else if (nearby > -1e5) level = std.min(nearby, target - 0.06);
      const goal = d.vec4f(target, was.x, sum.y / sum.z, level);
      const mixed = std.mix(was, goal, 1 - std.exp(-grid.now.$.dt * 6));
      easing.$[i] = d.vec4f(mixed.x, was.x, mixed.z, mixed.w);
    },
    { more: 1 },
  );

  const settled = eased.as('readonly');
  const writing = corners.as('mutable');
  const tilting = slopes.as('mutable');
  const commit = grid.kernel(
    'keep relief',
    (i) => {
      'use gpu';
      const along = grid.now.$.size + 1;
      const at = d.vec2i(d.i32(i % along), d.i32(std.intdiv(i, along)));
      let lean = d.vec2f();
      for (let k = -1; k <= 1; k++) {
        const w = d.f32(2 - std.abs(k)) / 8;
        const dx =
          settled.$[indexOf(at + d.vec2i(1, k))].x - settled.$[indexOf(at + d.vec2i(-1, k))].x;
        const dy =
          settled.$[indexOf(at + d.vec2i(k, 1))].x - settled.$[indexOf(at + d.vec2i(k, -1))].x;
        lean += d.vec2f(dx, dy) * w;
      }
      tilting.$[i] = d.vec2f(lean);
      writing.$[i] = d.vec4f(settled.$[i]);
    },
    { more: 1 },
  );

  return {
    buffer: corners,
    cornerAt,
    surfaceIn,
    surfaceAt,
    steepIn,
    leanIn,

    initAsync: () => pipelines.compile([settle, commit]),

    step(pass: TgpuComputePass) {
      settle.run(pass);
      commit.run(pass);
    },

    reset: () => corners.clear(),
    destroy() {
      for (const made of [corners, eased, slopes]) made.destroy();
    },
  };
}
