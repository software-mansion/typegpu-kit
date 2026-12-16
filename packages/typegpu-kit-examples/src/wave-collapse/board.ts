// The table the map is laid on: a dark plate ruled a line per cell, which shows until tiles cover it

import { cameras, materials, passes, shading } from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import { srgbToLinear } from '@typegpu/color';
import { d, std, tgpu } from 'typegpu';

/** How far the plate reaches past the map, and its thickness, in tiles. */
const PLATE = { margin: 1.5, thickness: 0.8 };
/** The plate's top, just under the tiles. */
const TOP = -0.01;
/** The ruled lines' half width, in tiles, and their opacity. */
const RULE = { half: 0.02, ink: 0.35 };

const SLATE = srgbToLinear(d.vec3f(0.13, 0.17, 0.26));
const INK = srgbToLinear(d.vec3f(0.42, 0.62, 0.85));

/** Cells across the map. */
export const across = tgpu.accessor(d.f32);

const plate = meshes.unindexed(meshes.box());

const Corner = d.struct({ position: d.vec4f, world: d.vec3f, normal: d.vec3f });
const Seen = d.struct({ color: d.vec4f });

export const board: passes.Drawing<typeof Corner, d.Infer<typeof Seen>> = {
  label: 'board',
  Vertex: Corner,

  at: (vertexIndex) => {
    'use gpu';
    const corner = plate.vertexAt(vertexIndex);
    const width = across.$ + PLATE.margin * 2;
    const world =
      corner.position * d.vec3f(width, PLATE.thickness, width) +
      d.vec3f(0, TOP - PLATE.thickness / 2, 0);
    return Corner({ position: cameras.toClip(world), world, normal: corner.normal });
  },

  pixelOf: (corner) => {
    'use gpu';
    const at = corner.world.xz;
    const pixel = std.max(std.fwidth(at), d.vec2f(1e-5));
    // Distance to the nearest line, which fades out as lines come closer than pixels
    const away = std.abs(std.fract(at + 0.5) - 0.5);
    const line = std.saturate((RULE.half - away) / pixel + 0.5) * std.saturate(1 - pixel * 2);
    const out = std.max(std.abs(at.x), std.abs(at.y));
    const top = out < across.$ / 2 + RULE.half && corner.normal.y > 0.5;
    const ink = std.select(0, std.max(line.x, line.y) * RULE.ink, top);

    const material = materials.glossy(std.mix(SLATE, INK, ink), 0.6);
    const light = shading.shade(material, shading.pointAt(corner.world, corner.normal));
    return Seen({ color: d.vec4f(light, 1) });
  },

  color: passes.shaded,
  primitive: { cullMode: 'back' },
  draw: (pass) => pass.draw(plate.vertexCount),
};
