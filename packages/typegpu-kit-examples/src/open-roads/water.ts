// Lakes and the sea, a quad for every cell that water may reach, and the sides of the block of land
// that the map is cut from

import { cameras, materials, passes, shading } from '@typegpu/kit';
import { srgbToLinear } from '@typegpu/color';
import { perlin2d } from '@typegpu/noise';
import { d, std, tgpu } from 'typegpu';
import type { Grid } from './grid.ts';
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
  depth: d.f32,
  /** How fast it gets deeper away from the shore. */
  shelf: d.f32,
  /** 1 where a river comes in, which keeps the foam off its mouth. */
  mouth: d.f32,
  warmth: d.f32,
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

  /** 1 at a corner where a river comes in, or 0. */
  const mouthAt = (corner: d.v2i) => {
    'use gpu';
    for (let k = d.u32(0); k < 4; k++) {
      const cell = corner - d.vec2i(d.i32(k & 1), d.i32(k >>> 1));
      if (grid.inside(cell) && land.sites.$[grid.indexOf(cell)].rivers !== 0) return d.f32(1);
    }
    return d.f32(0);
  };

  const water: passes.Drawing<typeof WaterCorner, d.Infer<typeof Seen>> = {
    label: 'water',
    Vertex: WaterCorner,
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      const cell = grid.cellAt(instanceIndex);
      let shows = false;
      for (let k = d.u32(0); k < 4; k++) {
        const corner = relief.surfaceIn(cell, d.vec2f(d.f32(k & 1), d.f32(k >>> 1)));
        if (corner.w > corner.x - HIDDEN) shows = true;
      }
      const share = d.vec2f(QUAD.$[vertexIndex]);
      const here = relief.surfaceIn(cell, share);
      const at = grid.worldAt(d.vec2f(cell) + share);
      const world = d.vec3f(at.x, here.w, at.y);
      let position = cameras.toClip(world);
      if (!shows) position = d.vec4f(0, 0, -1, 1);
      const shelf = std.length(relief.leanIn(cell, share));
      const mouth = mouthAt(cell + QUAD.$[vertexIndex]);
      // Below zero under the land, so that it is zero right at the shore
      const depth = here.w - here.x;
      return WaterCorner({
        position,
        world,
        depth: std.select(depth, std.max(depth, RIVER_DEPTH), mouth > 0),
        shelf,
        mouth,
        warmth: here.z,
      });
    },
    pixelOf: (corner) => {
      'use gpu';
      const up = d.vec3f(0, 1, 0);
      const light = waterLit(
        corner.world,
        up,
        std.max(corner.depth, 0),
        corner.depth / std.max(corner.shelf, 0.04) + corner.mouth,
        corner.warmth,
      );
      const ring = aim.ringAt(corner.world.xz);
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
      const size = d.i32(now.$.size);
      const side = std.intdiv(instanceIndex, now.$.size);
      const along = d.i32(instanceIndex % now.$.size);
      const quad = QUAD.$[vertexIndex % 6];
      const wet = vertexIndex >= 6;

      // Anticlockwise round the map seen from above, so each side faces out
      const k = along + quad.x;
      let at = d.vec2i(size - k, 0);
      let normal = d.vec3f(0, 0, -1);
      if (side === 1) {
        at = d.vec2i(size, size - k);
        normal = d.vec3f(1, 0, 0);
      } else if (side === 2) {
        at = d.vec2i(k, size);
        normal = d.vec3f(0, 0, 1);
      } else if (side === 3) {
        at = d.vec2i(0, k);
        normal = d.vec3f(-1, 0, 0);
      }
      const here = relief.cornerAt(at);
      const ground = here.x;
      let y = std.select(ground - GROUND * 0.9, d.f32(BASE), quad.y === 1);
      if (wet) y = std.select(std.max(here.w, ground), ground, quad.y === 1);
      const there = grid.worldAt(d.vec2f(at));
      const world = d.vec3f(there.x, y, there.y);
      return SideCorner({
        position: cameras.toClip(world),
        world,
        normal,
        top: std.select(ground, std.max(here.w, ground), wet),
        water: std.select(d.u32(0), 1, wet),
      });
    },
    pixelOf: (corner) => {
      'use gpu';
      const along = corner.world.x + corner.world.z;
      const wave = perlin2d.sample(d.vec2f(along * 0.11, 3.7)) * 1.1;
      const grain = perlin2d.sample(d.vec2f(along * 0.9, corner.world.y * 2.6)) * 0.25;
      const under = corner.top - corner.world.y;
      const band = corner.world.y * 1.3 + wave + grain * 0.5;
      let color = std.mix(CLAY, STONE, std.smoothstep(0.35, 0.45, std.fract(band * 0.5)));
      color = std.mix(color, SLATE, std.smoothstep(0.72, 0.78, std.fract(band * 0.5)));
      color = std.mix(SOIL, color, std.smoothstep(0.35, 0.5, under + grain));
      color *= 1 + grain * 0.5;
      let roughness = d.f32(0.95);
      if (corner.water === 1) {
        color = std.mix(WATER, ABYSS, std.saturate(under * 0.6));
        roughness = 0.25;
      }
      const light = shading.shade(
        materials.glossy(color, roughness),
        shading.pointAt(corner.world, corner.normal),
      );
      return Seen({ color: d.vec4f(light, 1) });
    },
    color: passes.shaded,
    draw: (pass) => pass.draw(12, across() * 4),
  };

  return { water, sides };
}
