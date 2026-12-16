// The ground as it is drawn: eased corner heights, warmth, water level and Sobel slopes

import { pipelines } from '@typegpu/kit';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { bilerp, LARGEST, STEPS, type Grid } from './grid.ts';
import { WET, type Ground } from './land.ts';
import { roadsOf } from './rules.ts';
import type { Display } from './shown.ts';

const CORNERS = (LARGEST + 1) * (LARGEST + 1);
export const EASES = 2.4;
const BOX16 = [-2, -1, 0, 1].flatMap((y) => [-2, -1, 0, 1].map((x) => [x, y] as const));

export type Relief = ReturnType<typeof createRelief>;

export function createRelief(root: TgpuRoot, grid: Grid, land: Ground, display: Display) {
  /** Height, height a frame before, warmth and water level. */
  const corners = root.createBuffer(d.arrayOf(d.vec4f, CORNERS)).$usage('storage').$name('corners');
  const eased = root.createBuffer(d.arrayOf(d.vec4f, CORNERS)).$usage('storage').$name('eased');
  const reading = corners.as('readonly');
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
  const slopeAt = (at: d.v2i) => {
    'use gpu';
    const dx = cornerAt(at + d.vec2i(1, 0)).x - cornerAt(at - d.vec2i(1, 0)).x;
    const dy = cornerAt(at + d.vec2i(0, 1)).x - cornerAt(at - d.vec2i(0, 1)).x;
    return d.vec2f(dx, dy) * 0.5;
  };
  const surfaceIn = bilerp(cornerAt);
  const leanIn = bilerp(slopeAt);
  const surfaceAt = (world: d.v2f) => {
    'use gpu';
    const size = d.f32(grid.now.$.size);
    const at = std.clamp(grid.cellsAt(world), d.vec2f(0), d.vec2f(size));
    const cell = std.min(std.floor(at), d.vec2f(size - 1));
    return surfaceIn(d.vec2i(cell), at - cell);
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
      for (const off of tgpu.unroll(BOX16)) {
        const cell = at + d.vec2i(off[0], off[1]);
        if (grid.inside(cell)) {
          const j = grid.indexOf(cell);
          const site = land.sites.$[j];
          const wet = (site.kind & WET) !== 0;
          if (wet) nearby = std.max(nearby, site.level);
          if (off[0] >= -1 && off[0] <= 0 && off[1] >= -1 && off[1] <= 0) {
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
      }
      let around = d.f32(0);
      for (const s of tgpu.unroll(std.range(4))) {
        const b = cornerAt(at + STEPS.$[s]);
        around += std.max(b.x, b.w) * 0.25;
      }
      let target = std.mix(sum.x / sum.z, around, graded);
      if (paved) target = std.max(target, tide + 0.16);
      else if (flows && tide > -1e5) target = std.min(target, tide - 0.24);
      let level = target - 0.6;
      if (tide > -1e5) level = tide;
      else if (nearby > -1e5) level = std.min(nearby, target - 0.06);
      const mixed = std.mix(
        was,
        d.vec4f(target, was.x, sum.y / sum.z, level),
        1 - std.exp(-grid.now.$.dt * 6),
      );
      easing.$[i] = d.vec4f(mixed.x, was.x, mixed.z, mixed.w);
    },
    { more: 1 },
  );

  const settled = eased.as('readonly');
  const writing = corners.as('mutable');
  const commit = grid.kernel(
    'keep relief',
    (i) => {
      'use gpu';
      writing.$[i] = d.vec4f(settled.$[i]);
    },
    { more: 1 },
  );

  return {
    buffer: corners,
    cornerAt,
    slopeAt,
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
      for (const made of [corners, eased]) made.destroy();
    },
  };
}
