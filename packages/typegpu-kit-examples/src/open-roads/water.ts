// Lakes and the sea, a quad for every cell that water may reach, and the sides of the block of land
// that the map is cut from

import { cameras, materials, passes, shading } from '@typegpu/kit';
import { srgbToLinear } from '@typegpu/color';
import { perlin2d } from '@typegpu/noise';
import { d, std, tgpu } from 'typegpu';
import { STEPS, type Grid } from './grid.ts';
import type { Aim } from './aim.ts';
import type { Ground } from './land.ts';
import { RIVER_DEPTH, waterLit } from './palette.ts';
import type { Relief } from './relief.ts';
import { GROUND } from './rules.ts';

/** How far below the sea the block goes. */
const BASE = -2.4;
/** How far under the ground a cell's water has to be for none of it to show. */
const HIDDEN = 0.35;

const QUAD = tgpu.const(d.arrayOf(d.vec2i, 6), [
  d.vec2i(0, 0),
  d.vec2i(0, 1),
  d.vec2i(1, 0),
  d.vec2i(1, 0),
  d.vec2i(0, 1),
  d.vec2i(1, 1),
]);

const SOIL = srgbToLinear(d.vec3f(0.42, 0.29, 0.2));
const CLAY = srgbToLinear(d.vec3f(0.62, 0.45, 0.32));
const STONE = srgbToLinear(d.vec3f(0.47, 0.45, 0.45));
const SLATE = srgbToLinear(d.vec3f(0.3, 0.31, 0.36));
const WATER = srgbToLinear(d.vec3f(0.16, 0.42, 0.58));
const ABYSS = srgbToLinear(d.vec3f(0.05, 0.18, 0.34));

const Seen = d.struct({ color: d.vec4f });
const WaterCorner = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  /** How deep it is, how far from the shore in tiles and how warm. */
  water: d.vec3f,
});
const SideCorner = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  normal: d.vec3f,
  /** The height of the ground over it. */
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
      let shows = false;
      let mouth = d.f32(0);
      for (let k = 0; k < 4; k++) {
        const near = d.vec2i(k & 1, k >> 1);
        const corner = relief.cornerAt(cell + near);
        if (corner.w > corner.x - HIDDEN) shows = true;
        // Foam keeps off where a river comes in
        const beside = cell + QUAD.$[vertexIndex] - near;
        if (grid.inside(beside) && land.sites.$[grid.indexOf(beside)].rivers !== 0) mouth = 1;
      }
      const here = relief.cornerAt(cell + QUAD.$[vertexIndex]);
      const at = grid.worldAt(d.vec2f(cell + QUAD.$[vertexIndex]));
      const world = d.vec3f(at.x, here.w, at.y);
      // Below zero under the land, so that it is zero right at the shore
      const depth = here.w - here.x;
      const shelf = std.length(relief.leanIn(cell, d.vec2f(QUAD.$[vertexIndex])));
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
    pixelOf: (corner) => {
      'use gpu';
      const up = d.vec3f(0, 1, 0);
      const light = waterLit(
        corner.world,
        up,
        std.max(corner.water.x, 0),
        corner.water.y,
        corner.water.z,
      );
      const ring = aim.markAt(corner.world.xz, d.f32(0));
      return Seen({ color: d.vec4f(std.mix(light, d.vec3f(1.6), ring), 1) });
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
      // Anticlockwise round the map seen from above, so each side faces out
      const out = d.vec2f(STEPS.$[side]);
      const ahead = d.vec2f(STEPS.$[(side + 3) & 3]);
      const k = d.f32((instanceIndex % now.$.size) + d.u32(quad.x));
      const at = (out - ahead + 1) * (d.f32(now.$.size) / 2) + ahead * k;
      const here = relief.cornerAt(d.vec2i(at));
      const top = std.select(here.x, std.max(here.w, here.x), wet);
      let y = std.select(here.x - GROUND * 0.9, d.f32(BASE), quad.y === 1);
      if (wet) y = std.select(top, here.x, quad.y === 1);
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
    pixelOf: (corner) => {
      'use gpu';
      const world = corner.world;
      const along = world.x + world.z;
      const grain = perlin2d.sample(d.vec2f(along * 0.9, world.y * 2.6)) * 0.25;
      const under = corner.top - world.y;
      // Strata of clay, stone and slate that wave along it, under a layer of soil
      const band = std.fract(
        world.y * 0.65 + perlin2d.sample(d.vec2f(along * 0.11, 3.7)) * 0.55 + grain * 0.25,
      );
      let color = std.mix(CLAY, STONE, std.smoothstep(0.35, 0.45, band));
      color = std.mix(color, SLATE, std.smoothstep(0.72, 0.78, band));
      color = std.mix(SOIL, color, std.smoothstep(0.35, 0.5, under + grain)) * (1 + grain * 0.5);
      if (corner.water === 1) color = std.mix(WATER, ABYSS, std.saturate(under * 0.6));
      const material = materials.glossy(color, std.select(d.f32(0.95), 0.25, corner.water === 1));
      const light = shading.shade(material, shading.pointAt(world, corner.normal));
      return Seen({ color: d.vec4f(light, 1) });
    },
    color: passes.shaded,
    draw: (pass) => pass.draw(12, across() * 4),
  };

  return { water, sides };
}
