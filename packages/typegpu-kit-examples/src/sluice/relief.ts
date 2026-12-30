// The slab and the water on it, drawn as one sheet over the page's cells that stands on the stone
// where it is dry and on the water where it is wet. A pixel under water looks down to the bed

import { cameras, materials, passes, shading, type Inject } from '@typegpu/kit';
import { srgbToLinear } from '@typegpu/color';
import * as sdf from '@typegpu/sdf';
import { d, std, tgpu, type TgpuRoot, type TgpuUniform } from 'typegpu';
import type { Grain } from './grain.ts';
import { FILM, type Growth } from './growth.ts';
import { APPEARANCE, MOST, ROWS, type Plan } from './layout.ts';
import { CORNER, outlineOf, type Stone } from './stone.ts';
import { sunlit } from './sunlight.ts';

const srgb = (r: number, g: number, b: number) => srgbToLinear(d.vec3f(r, g, b));

/** Sandstone, light and dark beds of it, and the damp and the cut stone. */
const SAND = srgb(0.87, 0.69, 0.45);
const RUST = srgb(0.79, 0.55, 0.32);
const PALE = srgb(0.93, 0.81, 0.6);
const MOSS = srgb(0.46, 0.55, 0.17);
const DEEP_MOSS = srgb(0.14, 0.27, 0.1);
const CLAY = srgb(0.62, 0.52, 0.42);
const GLAZE = srgb(0.99, 0.97, 0.91);
const BRICK = srgb(0.7, 0.18, 0.1);
/** Tile glazes from the first row to the last. */
const GLAZES = tgpu.const(d.arrayOf(d.vec3f, ROWS), [
  srgb(0.1, 0.55, 0.86),
  srgb(0.93, 0.25, 0.2),
  srgb(0.93, 0.28, 0.5),
  srgb(0.36, 0.3, 0.78),
  srgb(0.02, 0.6, 0.45),
]);

/** Light a unit of water swallows, and the light it gives back once deep. */
const ABSORBS = d.vec3f(7.5, 1.7, 1.1);
const LAGOON = srgb(0.05, 0.66, 0.68);
/** Sky overhead and near the horizon, as the water mirrors it. */
const ZENITH = srgb(0.62, 0.8, 0.93);
const DAWN = srgb(1, 0.88, 0.72);
/** How far moss stands off the stone. */
const PILE = 0.055;
/** Grid vertices beyond the page on each side, which fold down into the slab's walls. */
const SKIRT = 2;

const ReliefVertex = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  page: d.vec2f,
  /** 0 on top of the slab and 1 at the foot of its walls. */
  down: d.f32,
});

/** Sandstone from its blotches, its pale beds and two rolls of its grain, each 0 to 1. */
const sand = (blotch: number, bed: number, speck: number, pore: number) => {
  'use gpu';
  let color = std.mix(SAND, RUST, std.saturate(blotch + 0.32));
  color = std.mix(color, PALE, std.saturate(bed + 0.18) * 0.6);
  return color * (0.78 + 0.44 * speck) * (1 - 0.45 * std.smoothstep(0.72, 0.9, pore));
};

export interface ReliefOptions {
  readonly stone: Stone;
  readonly growth: Growth;
  readonly grain: Grain;
  readonly seconds: TgpuUniform<d.F32>;
  /** From a meadow, 0, to an orchard, 1. */
  readonly orchard: TgpuUniform<d.F32>;
  readonly fill: Inject;
}

export function createRelief(root: TgpuRoot, options: ReliefOptions) {
  const { stone, growth, grain, seconds, orchard, fill } = options;
  const { page } = stone;

  const indices = root
    .createBuffer(d.arrayOf(d.u32, (MOST.cells + 8 * (MOST.columns + MOST.rows)) * 6))
    .$usage('index');
  let count = 0;

  /** Columns of grid vertices. */
  const stride = () => {
    'use gpu';
    return page.$.grid.x + 1 + 2 * SKIRT;
  };

  const at = (vertexIndex: number) => {
    'use gpu';
    const cell = d.vec2f(d.f32(vertexIndex % stride()), d.f32(std.intdiv(vertexIndex, stride())));
    let p = (cell - SKIRT) / page.$.cells;
    const size = page.$.size;
    // Vertices at the outline move onto it, and those past it go down to the table
    const away = outlineOf(p, size);
    let down = d.f32();
    if (away > -1.2 / page.$.cells) {
      const step = 0.004;
      const out = std.normalize(
        d.vec2f(
          outlineOf(p + d.vec2f(step, 0), size) - outlineOf(p - d.vec2f(step, 0), size),
          outlineOf(p + d.vec2f(0, step), size) - outlineOf(p - d.vec2f(0, step), size),
        ),
      );
      p -= out * away;
      down = std.step(0.0001, away);
    }
    const top = growth.surface(p);
    const height = stone.form(p, 0).w + std.max(top.x, top.y * PILE * std.step(top.x, 0));
    const world = d.vec3f(p.x - size.x / 2, height * (1 - down), p.y - size.y / 2);
    return ReliefVertex({ position: cameras.toClip(world), world, page: d.vec2f(p), down });
  };

  /** The place just inside the slab's edge that is nearest to `p`. */
  const lipOf = (p: d.v2f) => {
    'use gpu';
    const core = std.clamp(p, d.vec2f(CORNER), page.$.size - CORNER);
    const out = p - core;
    return core + out * (std.min(std.length(out), CORNER - 0.04) / std.max(std.length(out), 0.001));
  };

  const wall = (vertex: d.InferGPU<typeof ReliefVertex>, facing: d.v3f, level: number) => {
    'use gpu';
    const p = vertex.world;
    const along = d.vec2f(p.x + p.z, p.y);
    const rough = grain.at(along * d.vec2f(0.16, 0.7), level);
    const normal = std.normalize(facing + d.vec3f(rough.x, rough.y * 1.6, rough.x) * 0.16);
    // Chiselled courses
    const course = std.smoothstep(0.0, 0.03, std.abs(std.fract(p.y * 1.6 + rough.z * 0.16) - 0.5));
    // Beds run through the whole block, a little out of level
    const blotch = grain.at(p.xz * 0.05 + p.y * 0.045, level).z;
    const layer = p.y * 1.3 + blotch * 0.35 + p.x * 0.02;
    const band = grain.at(d.vec2f(layer * 0.42, 0.37), 1).z;
    const fine = grain.at(d.vec2f(layer * 2.3, 0.71), 1).z;
    const grit = grain.at(along * 1.9, level).w;
    const stoneColor =
      sand(blotch * 0.42 + band * 0.5, fine * 0.5 - blotch * 0.2, grit, rough.w) *
      (0.72 + 0.28 * course);
    const material = materials.matte(stoneColor);
    material.occlusion = 0.35 + 0.65 * std.smoothstep(0, 0.5, p.y);
    const dry = shading.shade(material, shading.pointAt(p, normal));

    // What spills over the edge runs down it
    const lip = lipOf(vertex.page);
    const spilt = growth.surface(lip).x + (rough.z + 0.2) * 0.012;
    const curtain = grain.at(d.vec2f(along.x * 0.8, p.y * 0.16 + seconds.$ * 0.9), level);
    const threads = grain.at(d.vec2f(along.x * 2.3, p.y * 0.3 + seconds.$ * 1.3), level).w;
    const white = std.saturate(0.35 + curtain.z * 0.8 + (threads - 0.5) * 1.1);
    const sheet = std.mix(LAGOON * 0.55, d.vec3f(0.86, 0.94, 0.97), white);
    return std.mix(dry, sheet, std.smoothstep(FILM * 2.5, FILM * 6, spilt) * 0.92);
  };

  /** The stone and what grows on it at `q`, sunlit by `focus`. */
  const ground = (
    q: d.v2f,
    world: d.v3f,
    state: d.v4f,
    drift: d.v4f,
    mud: number,
    under: number,
    level: number,
    share: number,
    focus: number,
  ) => {
    'use gpu';
    const form = stone.form(q, level);
    const marks = stone.marks(q, level);
    const fuzz = grain.at(q * 0.62, level + 0.5);
    const grit = grain.at(q * 1.7, level + 1.5);
    const damp = std.max(drift.w, under);
    const cut = marks.z;
    const tile = marks.x * (1 - under);

    const plaque = page.$.plaque;
    const button = sdf.sdRoundedBox2d(q - plaque.xy, plaque.zw, plaque.w);

    const blotch = grain.at(q * 0.05, level).z;
    let color = sand(blotch * 0.42, blotch * -0.2, grit.w, fuzz.w);
    color = color * std.mix(d.vec3f(1), d.vec3f(0.56, 0.48, 0.43), cut);
    color = std.mix(color, GLAZE * 0.92, marks.y * (1 - marks.x) * (1 - under * 0.5));
    // Ground that has been wet and is dry again cracks
    const caked = std.saturate(mud * 1.3 - damp * 1.3) * (1 - tile) * (1 - cut);
    const crack = std.smoothstep(0.075, 0.02, marks.w) * (0.34 + 0.8 * caked);
    color = color * (1 - crack * (1 - damp) * (1 - tile) * (1 - cut * 0.8));
    color = color * std.mix(d.vec3f(1), d.vec3f(0.5, 0.46, 0.42), damp * damp * 0.9);

    let slope = form.xy + (grit.xy * 0.12 + fuzz.xy * 0.05) * (1 - tile) * (1 - marks.y);
    let rough = std.mix(d.f32(0.95), d.f32(0.42), damp * damp);

    // Moss: cushions with a pile, thin where it is young
    const cover =
      std.smoothstep(0.3, 0.52, state.y + (fuzz.w - 0.5) * 0.5 + fuzz.z * 0.12) *
      (1 - under) *
      (1 - marks.y) *
      (1 - tile) *
      std.smoothstep(0, 0.02, button);
    const lush = std.saturate(0.45 + fuzz.z * 0.9 + (fuzz.w - 0.5) * 0.9);
    const green = std.mix(DEEP_MOSS, MOSS, lush);
    color = std.mix(color, green, cover);
    slope = std.mix(slope, form.xy * 0.5 + fuzz.xy * 0.75 + grit.xy * 0.5, cover);
    rough = std.mix(rough, 0.95, cover);

    // Icon tiles: dusty clay that turns to glaze as the water comes
    const row = d.u32(stone.rowAt(q.y));
    const awake = std.smoothstep(0.25, 0.75, drift.w);
    const glaze = GLAZES.$[row]!;
    const dull = std.mix(CLAY, glaze, 0.72);
    const enamel = std.mix(std.mix(dull, glaze, awake), GLAZE, marks.y);
    color = std.mix(color, enamel, tile);
    rough = std.mix(rough, std.mix(d.f32(0.8), d.f32(0.16), awake), tile);

    // The button that breaks the dam
    const painted = std.smoothstep(0.02, -0.02, button);
    color = std.mix(color, std.mix(BRICK, GLAZE, cut), painted * 0.92);
    rough = std.mix(rough, 0.45, painted);

    // The half of the segmented control that the stream runs through is filled with its glaze
    const control = page.$.controls[APPEARANCE]!;
    const middle = (control.x + control.y) / 2;
    const orchardSide = std.smoothstep(middle - 0.05, middle + 0.05, q.x);
    const chosen = std.mix(1 - orchard.$, orchard.$, orchardSide);
    const half = d.vec2f((control.y - control.x) / 4 - 0.12, control.w);
    const heart = d.vec2f(std.mix(control.x + half.x, control.y - half.x, orchardSide), control.z);
    const within = sdf.sdRoundedBox2d(q - heart, half, control.w * 0.9);
    const letters = marks.y * (1 - marks.x) * std.step(within, 0.04);
    color = std.mix(color, GLAZE * std.mix(d.f32(0.42), d.f32(1.12), chosen), letters);
    const inlay = std.smoothstep(0.02, -0.2, within) * chosen * cut * (1 - letters);
    color = std.mix(color, GLAZES.$[APPEARANCE]!, 0.7 * inlay);

    const normal = std.normalize(d.vec3f(-slope.x, 1, -slope.y));
    const material = materials.glossy(color, rough);
    material.occlusion = form.z * form.z;
    const point = shading.pointAt(world, normal);
    return sunlit(material, point, share) * (1 + focus);
  };

  /** Slopes of the ripples that ride the current: two copies of a pattern, each reset in turn. */
  const ripples = (p: d.v2f, speed: d.v2f, level: number) => {
    'use gpu';
    const time = seconds.$ * 1.4;
    const first = std.fract(time);
    const second = std.fract(time + 0.5);
    const a = grain.at((p - speed * (first * 0.7)) * 0.55 + std.floor(time) * 0.37, level);
    const b = grain.at((p - speed * (second * 0.7)) * 0.55 + std.floor(time + 0.5) * 0.61, level);
    return std.mix(a, b, std.abs(first * 2 - 1));
  };

  const pixelOf = (vertex: d.InferGPU<typeof ReliefVertex>) => {
    'use gpu';
    const world = vertex.world;
    const facing = std.normalize(std.cross(std.dpdy(world), std.dpdx(world)));
    const texels = std.length(std.fwidth(vertex.page)) * 0.7;
    const level = std.max(0, std.log2(texels * page.$.cells * 3));
    const eye = cameras.current.$.position;
    const view = std.normalize(eye - world);
    const p = vertex.page;
    const state = growth.surface(p);
    const edge = std.max(std.fwidth(state.x), 0.0004);
    if (vertex.down > 0.02) {
      return d.vec4f(wall(vertex, facing, level), 1);
    }

    const drift = growth.drift(p);
    const mud = growth.mud(p);
    const wet = std.smoothstep(-0.5, 0.5, (state.x - FILM * 0.5) / edge);
    const deep = std.max(state.x, 0) * wet;

    const rush = std.length(drift.xy);
    let waves = d.vec4f();
    let slope = state.zw * 0.8;
    let q = d.vec2f(p);
    let caustic = d.f32();
    if (wet > 0) {
      waves = ripples(p, drift.xy, level);
      const calm = std.smoothstep(0.004, 0.06, deep);
      slope += waves.xy * (0.035 + 0.11 * std.saturate(rush * 0.4)) * calm;
      // Down through the water to the bed, where its waves gather the light
      const lean = (view.xz / view.y) * 0.72 + slope * 0.35;
      q = p - lean * deep;
      const net = grain.at(q * 0.42 + d.vec2f(seconds.$ * 0.021, 0) + slope * 0.02, level);
      const mesh = grain.at(q * 0.47 - d.vec2f(0, seconds.$ * 0.024) + slope * 0.02, level);
      const line = 1 - std.saturate(std.abs(net.z + mesh.z) * 3.2);
      caustic = line * line * line * std.smoothstep(0.01, 0.07, deep) * std.exp(-deep * 7);
    }
    const normal = std.normalize(d.vec3f(-slope.x, 1, -slope.y));

    const share = shading.sunShare(shading.pointAt(world, std.mix(facing, normal, wet)));
    let color = ground(q, world, state, drift, mud, wet, level, share, caustic * 1.3);
    if (wet > 0) {
      const marks = stone.marks(p, level);
      const sun = shading.settings().sunDirection;
      const path = deep * (1.15 + 1 / std.max(view.y, 0.35));
      // Raised letters stand clear of the water, and carved ones glow with it
      const raised = marks.y * (1 - marks.x);
      const word = std.smoothstep(1.2, 0, stone.wordsAway(p));
      const through = std.exp(ABSORBS * -path * (1 - 0.85 * raised) * (1 + 3 * word * marks.z));
      const glow = std.mix(0.6 + 0.5 * share, 1.45, word * marks.z);
      let water = color * through + LAGOON * (1 - through) * glow;

      const facingEye = std.saturate(std.dot(normal, view));
      const mirror = 0.02 + 0.98 * (1 - facingEye) ** 5;
      const up = std.reflect(view * -1, normal);
      const sky = std.mix(DAWN, ZENITH, std.saturate(up.y * 1.5 - 0.45)) * 1.25;
      water = std.mix(water, sky, std.min(mirror * 1.7, 0.85));
      // The sun on the capillary waves, which tilt far more than the surface does
      const half = std.normalize(sun + view);
      const fine = ripples(p * 1.7 + waves.xy * 0.03, drift.xy * 1.7, level * 0.6);
      const sway = std.sin(seconds.$ * 3.2 + fine.z * 17 + waves.z * 9) * 0.5 + 0.5;
      const facet = std.normalize(normal + d.vec3f(fine.x, 0, fine.y) * (0.3 + 0.18 * sway));
      const glint = std.saturate(std.dot(facet, half)) ** 190;
      water +=
        d.vec3f(1, 0.93, 0.8) *
        ((glint * 9) / (1 + level)) *
        share *
        std.smoothstep(0.006, 0.03, deep);

      // White water, torn along the current
      const torn = grain.at((p - drift.xy * std.fract(seconds.$) * 0.25) * 1.3, level);
      const threads = grain.at(d.vec2f(p.x * 1.7, p.y * 0.35 - seconds.$ * 0.7), level).w - 0.5;
      const ragged = (waves.z + torn.w - 0.5) * 0.35 + threads * 0.9;
      const froth = std.smoothstep(0.38, 0.85, drift.z * 1.1 + ragged * (0.4 + 0.6 * drift.z));
      // Where it falls, clear sheets show between white threads
      const steep = std.smoothstep(0.7, 1.8, std.length(state.zw));
      const strand = grain.at(d.vec2f(p.x * 2.6, world.y * 0.5 + seconds.$ * 1.1), level).w;
      const white = std.mix(froth, std.smoothstep(0.4, 0.72, strand) * 0.8 + 0.12, steep);
      water = std.mix(water, d.vec3f(0.92, 0.98, 1) * (0.76 + 0.44 * share), white * 0.88);

      // The skin of the water climbs the shore and catches the light
      const rim = std.smoothstep(0.022, 0.007, state.x) * std.smoothstep(0.0, 0.004, state.x);
      water += d.vec3f(0.9, 0.95, 0.9) * rim * 0.16 * (0.3 + share);
      color = std.mix(color, water, wet);
    }
    return d.vec4f(color, 1);
  };

  const drawing = passes
    .drawing({
      indices,
      Vertex: ReliefVertex,
      at,
      pixelOf,
      draw(pass) {
        pass.drawIndexed(count);
      },
      label: 'relief',
    })
    .pipe(fill);

  // The table under the slab
  const TableVertex = d.struct({ position: d.vec4f, world: d.vec3f });
  const CLOTH = srgb(0.93, 0.87, 0.78);
  const table = passes
    .drawing({
      Vertex: TableVertex,
      at: (vertexIndex) => {
        'use gpu';
        const corner = d.vec2f(d.f32(vertexIndex & 1), d.f32(vertexIndex >>> 1)) * 2 - 1;
        const world = d.vec3f(corner.x * 40, 0, corner.y * 40);
        return TableVertex({ position: cameras.toClip(world), world });
      },
      pixelOf: (vertex) => {
        'use gpu';
        const p = vertex.world;
        const texels = std.length(std.fwidth(p.xz));
        const level = std.max(0, std.log2(texels * 160));
        const weave = grain.at(p.xz * 0.31, level);
        const normal = std.normalize(d.vec3f(weave.x * 0.05, 1, weave.y * 0.05));
        const away = sdf.sdRoundedBox2d(p.xz, page.$.size / 2, CORNER);
        // Water that ran off the page: a puddle's stain, and froth where it lands
        const lip = lipOf(p.xz + page.$.size / 2);
        const ragged = away + (weave.z * 0.3 + (weave.w - 0.5) * 0.2) * 0.6;
        const stain =
          std.smoothstep(0.75, 0.6, ragged) * std.smoothstep(0.55, 0.9, growth.mud(lip));
        const landing =
          std.smoothstep(0.2, 0.02, ragged + 0.05 * std.sin(seconds.$ * 9 + p.x * 23)) *
          std.smoothstep(FILM, FILM * 4, growth.surface(lip).x);
        const cloth = CLOTH * (0.95 + 0.1 * weave.w) * (1 - 0.42 * stain);
        const material = materials.matte(std.mix(cloth, d.vec3f(0.95), landing * 0.85));
        material.occlusion = 1 - 0.75 * std.exp(-std.max(away, 0) * 2.4) * (1 - 0.7 * landing);
        return d.vec4f(shading.shade(material, shading.pointAt(p, normal)), 1);
      },
      primitive: { topology: 'triangle-strip' },
      draw(pass) {
        pass.draw(4);
      },
      label: 'table',
    })
    .pipe(fill);

  return {
    drawing,
    table,
    /** Lays the sheet over the cells of `plan`. */
    fit(plan: Plan) {
      const across = plan.grid[0] + 2 * SKIRT;
      const down = plan.grid[1] + 2 * SKIRT;
      const list = new Uint32Array(across * down * 6);
      let n = 0;
      for (let y = 0; y < down; y++) {
        for (let x = 0; x < across; x++) {
          const a = y * (across + 1) + x;
          const c = a + across + 1;
          list[n++] = a;
          list[n++] = c;
          list[n++] = a + 1;
          list[n++] = a + 1;
          list[n++] = c;
          list[n++] = c + 1;
        }
      }
      count = n;
      indices.write(list.buffer);
    },
  };
}
