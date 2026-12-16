// Lakes and the sea, plus the stratified sides of the land block

import { cameras, materials, passes, shading } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, tgpu } from 'typegpu';
import type { Aim } from './aim.ts';
import { STEPS, type Grid } from './grid.ts';
import type { Ground } from './land.ts';
import { hex, RIVER_DEPTH, waterLit } from './palette.ts';
import type { Relief } from './relief.ts';
import { GROUND } from './rules.ts';

const QUAD = tgpu.const(d.arrayOf(d.vec2i, 6), [
  d.vec2i(0, 0),
  d.vec2i(0, 1),
  d.vec2i(1, 0),
  d.vec2i(1, 0),
  d.vec2i(0, 1),
  d.vec2i(1, 1),
]);
const CORNERS_4 = [
  [0, 0],
  [1, 0],
  [0, 1],
  [1, 1],
] as const;

const Seen = d.struct({ color: d.vec4f });
const WaterCorner = d.struct({ position: d.vec4f, world: d.vec3f, water: d.vec3f });
const SideCorner = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  normal: d.vec3f,
  top: d.f32,
  water: d.u32,
});

export function createWaters(
  grid: Grid,
  land: Ground,
  aim: Aim,
  relief: Relief,
  across: () => number,
) {
  const { now } = grid;

  const water: passes.Drawing<typeof WaterCorner, d.Infer<typeof Seen>> = {
    label: 'water',
    Vertex: WaterCorner,
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      const cell = grid.cellAt(instanceIndex);
      const q = QUAD.$[vertexIndex];
      let shows = false;
      let mouth = d.f32(0);
      for (const off of tgpu.unroll(CORNERS_4)) {
        const near = d.vec2i(off[0], off[1]);
        const corner = relief.cornerAt(cell + near);
        if (corner.w > corner.x - 0.35) shows = true;
        const beside = cell + q - near;
        if (grid.inside(beside) && land.sites.$[grid.indexOf(beside)].rivers !== 0) mouth = 1;
      }
      const here = relief.cornerAt(cell + q);
      const at = grid.worldAt(d.vec2f(cell + q));
      const world = d.vec3f(at.x, here.w, at.y);
      const depth = here.w - here.x;
      const shelf = std.length(relief.leanIn(cell, d.vec2f(q)));
      return WaterCorner({
        position: std.select(d.vec4f(0, 0, -1, 1), cameras.toClip(world), shows),
        world,
        water: d.vec3f(
          std.select(depth, std.max(depth, RIVER_DEPTH), mouth > 0),
          depth / std.max(shelf, 0.04) + mouth,
          here.z,
        ),
      });
    },
    pixelOf: (c) => {
      'use gpu';
      const light = waterLit(
        c.world,
        d.vec3f(0, 1, 0),
        std.max(c.water.x, 0),
        c.water.y,
        c.water.z,
      );
      return Seen({
        color: d.vec4f(std.mix(light, d.vec3f(1.6), aim.markAt(c.world.xz, d.f32(0))), 1),
      });
    },
    color: passes.shaded,
    draw: (pass) => pass.draw(6, across() ** 2),
  };

  const sides: passes.Drawing<typeof SideCorner, d.Infer<typeof Seen>> = {
    label: 'sides',
    Vertex: SideCorner,
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      const side = std.intdiv(instanceIndex, now.$.size);
      const quad = QUAD.$[vertexIndex % 6];
      const wet = vertexIndex >= 6;
      const out = d.vec2f(STEPS.$[side]);
      const ahead = d.vec2f(STEPS.$[(side + 3) & 3]);
      const k = d.f32((instanceIndex % now.$.size) + d.u32(quad.x));
      const at = (out - ahead + 1) * (d.f32(now.$.size) * 0.5) + ahead * k;
      const here = relief.cornerAt(d.vec2i(at));
      const top = std.select(here.x, std.max(here.w, here.x), wet);
      const y = std.select(
        std.select(here.x - GROUND * 0.9, d.f32(-2.4), quad.y === 1),
        std.select(top, here.x, quad.y === 1),
        wet,
      );
      const there = grid.worldAt(at);
      const world = d.vec3f(there.x, y, there.y);
      return SideCorner({
        position: cameras.toClip(world),
        world,
        normal: d.vec3f(out.x, 0, out.y),
        top,
        water: std.select(d.u32(0), 1, wet),
      });
    },
    pixelOf: (c) => {
      'use gpu';
      const along = c.world.x + c.world.z;
      const grain = perlin2d.sample(d.vec2f(along * 0.9, c.world.y * 2.6)) * 0.25;
      const under = c.top - c.world.y;
      const band = std.fract(
        c.world.y * 0.65 + perlin2d.sample(d.vec2f(along * 0.11, 3.7)) * 0.55 + grain * 0.25,
      );
      let color = std.mix(hex('#9e7352'), hex('#787373'), std.smoothstep(0.35, 0.45, band));
      color = std.mix(color, hex('#4d4f5c'), std.smoothstep(0.72, 0.78, band));
      color =
        std.mix(hex('#6b4a33'), color, std.smoothstep(0.35, 0.5, under + grain)) *
        (1 + grain * 0.5);
      if (c.water === 1) color = std.mix(hex('#296b94'), hex('#0d2e57'), std.saturate(under * 0.6));
      const mat = materials.glossy(color, std.select(d.f32(0.95), 0.25, c.water === 1));
      return Seen({ color: d.vec4f(shading.shade(mat, shading.pointAt(c.world, c.normal)), 1) });
    },
    color: passes.shaded,
    draw: (pass) => pass.draw(12, across() * 4),
  };

  return { water, sides };
}
