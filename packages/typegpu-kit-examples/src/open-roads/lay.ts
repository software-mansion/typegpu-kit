// What stands where: a building on the lots beside the roads, plants on the rest and crops on the
// fields. Every piece keeps its own size, so whatever changes shrinks away and what takes its place
// grows in

import { srgbToLinear } from '@typegpu/color';
import { perlin2d, randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { lampOf } from './glow.ts';
import { CELLS, STEPS, type Grid } from './grid.ts';
import { WET, type Ground } from './land.ts';
import { CROPS } from './palette.ts';
import { modelOf, NOTHING, nothing, Piece } from './piece.ts';
import type { Relief } from './relief.ts';
import { SIDES } from './rules.ts';
import { PAVED, type Display } from './shown.ts';
import { BUILDINGS } from './tiles.ts';

/** Things that stand on a cell, at most. */
export const PER_CELL = 2;

/** Seconds a piece takes to go, and a plant, a crop and a building to grow. */
const GOES = 0.25;
const GROWS = { plant: 0.5, crop: 0.8, building: 0.7 };
/** Seconds after its road that a building starts, at most, and a plant. */
const WAITS = { building: 1.6, plant: 0.5 };
/** Seconds after the last tile has changed until nothing but the cars moves. */
export const GROWN = WAITS.building + GROWS.building + GOES;

/** How near a town's centre towers stand, from 0 to 1. */
const TOWERING = 0.62;
/** Cells a field is long and wide. */
const FIELD = d.vec2f(5, 3);

const linear = (r: number, g: number, b: number) => srgbToLinear(d.vec3f(r, g, b));
/** Roofs, which each house picks one of. */
const ROOFS = tgpu.const(
  d.arrayOf(d.vec3f, 6),
  [
    linear(0.86, 0.4, 0.29),
    linear(0.66, 0.33, 0.28),
    linear(0.42, 0.5, 0.63),
    linear(0.84, 0.62, 0.34),
    linear(0.45, 0.57, 0.46),
    linear(0.7, 0.66, 0.6),
  ].map((color) => color.mul(1.5)),
);
/** Leaves from green to red. */
const LEAVES = tgpu.const(d.arrayOf(d.vec3f, 6), [
  linear(0.43, 0.6, 0.24),
  linear(0.34, 0.53, 0.26),
  linear(0.56, 0.64, 0.25),
  linear(0.89, 0.67, 0.22),
  linear(0.87, 0.46, 0.19),
  linear(0.72, 0.29, 0.2),
]);
const PINE = linear(0.22, 0.42, 0.3);
const FROST = linear(0.86, 0.92, 0.96);
const TUFT = linear(0.5, 0.66, 0.3);
const GRANITE = linear(0.6, 0.59, 0.57);
const SANDSTONE = linear(0.75, 0.52, 0.36);

/** The first model and the count of houses, shops, towers and works. */
const DISTRICTS = tgpu.const(
  d.arrayOf(d.vec2u, 4),
  Object.values(BUILDINGS).map((names) => d.vec2u(modelOf(names[0]), names.length)),
);
const HOUSE = modelOf(BUILDINGS.houses[0]);
const TREE = modelOf('tree');
const PINES = modelOf('tree-pine');
const TUFTS = modelOf('grass');
const ROCKS = modelOf('rocks');
const CACTUS = modelOf('cactus');
const PALM = modelOf('palm');
export const LAMP = modelOf('lamp');
const WINDMILL = modelOf('windmill');
const TENT = modelOf('tent');
const SLOOP = modelOf('sloop');
/** Whether a model is a building, which all follow each other. */
export const isBuilding = (model: number) => {
  'use gpu';
  return model >= HOUSE && model < LAMP;
};

/** One of two models that follow each other, the second if `second`. */
const pair = (model: number, second: boolean) => {
  'use gpu';
  return d.u32(model) + std.select(d.u32(0), 1, second);
};

export function createLaying(
  root: TgpuRoot,
  grid: Grid,
  land: Ground,
  display: Display,
  relief: Relief,
) {
  const buffer = root
    .createBuffer(d.arrayOf(Piece, CELLS * PER_CELL))
    .$usage('storage')
    .$name('pieces');
  /** What grows on each cell's field, whether its rows run along z, and how far it has grown. */
  const cropsBuffer = root.createBuffer(d.arrayOf(d.vec3f, CELLS)).$usage('storage').$name('crops');
  const rows = buffer.as('mutable');
  const crops = cropsBuffer.as('mutable');
  const { now } = grid;
  const { shown } = display;
  const lampAt = lampOf(display);

  /** A tree, tuft or rock for the climate, or now and then a windmill or a tent. */
  const plantOn = (cell: d.v2i, i: number, surface: d.v4f, steep: number, first: boolean) => {
    'use gpu';
    const warmth = land.land.$[i].warmth;
    const cold = warmth < -0.34;
    const hot = warmth > 0.42;
    const town = shown.$[i].site.town;
    const row = nothing();
    const chance = randf.sample();
    const rare = randf.sample();
    const kind = randf.sample();
    row.position = d.vec3f(randf.sample() - 0.5, 0, randf.sample() - 0.5) * 0.68;
    row.yaw = randf.sample() * Math.PI * 2;
    row.size = std.mix(0.65, 1.1, randf.sample());
    row.tint = d.vec3f(1);
    if (first && town < 0.05 && rare < 0.008 && steep < 0.25) {
      row.model = std.select(d.u32(TENT), WINDMILL, surface.x > 2.2);
      row.size = 1;
      row.position = d.vec3f();
      return row;
    }
    if (steep > 1.1) return nothing();

    // Trees thin out uphill and in the heat, and stop at the snow
    let wooded = std.saturate(land.land.$[i].woods * 0.8 + 0.12 - town * 0.9);
    wooded *= 1 - std.smoothstep(3.4, 5.2, surface.x - warmth * 2);
    const damp = surface.x - surface.w < 0.45;
    if (hot) wooded = std.select(wooded * 0.18 + 0.03, 0.4, damp);
    if (chance < wooded) {
      if (hot) row.model = pair(std.select(d.u32(CACTUS), PALM, damp), kind > 0.5);
      else if (cold || std.saturate(surface.x * 0.22 - 0.35 - warmth * 0.6) > kind) {
        row.model = pair(PINES, kind > 0.4);
        const frost = std.max(
          std.smoothstep(-0.3, -0.6, warmth) * 0.8,
          std.smoothstep(2.8, 4.6, surface.x) * 0.6,
        );
        row.tint = std.mix(PINE, FROST, frost * (0.6 + rare * 0.4));
      } else {
        // Leaves turn by district
        const autumn = perlin2d.sample(d.vec2f(cell) * 0.045 + 61.3) * 2.6 + kind * 0.5 - 0.15;
        row.model = pair(TREE, kind > 0.55);
        row.tint = d.vec3f(
          LEAVES.$[std.max(d.u32(std.saturate(autumn) * 5.99), d.u32(kind * 2.99))],
        );
      }
    } else if (chance > 0.92 && !cold) {
      const rocky = hot || kind > 0.88 || steep > 0.6;
      row.model = std.select(d.u32(TUFTS), ROCKS, rocky);
      row.tint = d.vec3f(TUFT);
      if (rocky) {
        row.tint = std.mix(GRANITE, SANDSTONE, std.smoothstep(0, 0.5, warmth));
        row.size *= 0.35 + rare * 0.55;
      }
    }
    return row;
  };

  const lay = grid.kernel('lay pieces', (i) => {
    'use gpu';
    const cell = grid.cellAt(i);
    const at = grid.worldAt(d.vec2f(cell) + 0.5);
    const here = shown.$[i];
    const paved = (here.look & PAVED) !== 0;
    const surface = relief.surfaceIn(cell, d.vec2f(0.5));
    const steep = relief.steepIn(cell);
    const open = here.look === here.next && here.at >= 0 && (here.look & 255) === 0;
    const wet = (here.site.kind & WET) !== 0 || surface.w > surface.x + 0.02;

    // Fields lie in strips around the towns, each of one crop
    const strip = std.floor(d.f32(cell.y) / FIELD.y);
    randf.seed2(d.vec2f(strip, 7.7));
    randf.seed2(d.vec2f(std.floor(d.f32(cell.x) / FIELD.x + randf.sample()), strip) + 0.37);
    const crop = d.u32(randf.sample() * (CROPS + 0.99));
    const runs = std.select(d.f32(0), 1, randf.sample() > 0.5);
    const sown = open && !paved && !wet && crop > 0 && here.site.farm > 0.5 && steep < 0.45;
    let sowing = d.vec3f(crops.$[i]);
    const grows = now.$.dt / GROWS.crop;
    if (sown && sowing.x === d.f32(crop) && sowing.y === runs)
      sowing.z = std.min(sowing.z + grows, 1);
    else sowing.z = std.max(sowing.z - grows * 2, 0);
    if (sowing.z <= 0) sowing = d.vec3f(d.f32(crop), runs, 0);
    crops.$[i] = d.vec3f(sowing);

    // A building faces an open road beside its lot
    randf.seed2(d.vec2f(cell) + 0.71);
    const first = d.u32(randf.sample() * 4);
    let side = d.u32(SIDES);
    for (let k = d.u32(0); k < SIDES; k++) {
      const turned = (first + k) & 3;
      const beside = cell + STEPS.$[turned];
      const road = grid.inside(beside) && display.openAt(grid.indexOf(beside)) !== 0;
      if (open && !wet && steep < 0.5 && side === SIDES && road) side = turned;
    }
    const lot =
      side < SIDES && randf.sample() < std.mix(d.f32(0.07), 0.94, std.sqrt(here.site.town));
    const since = now.$.time - here.at;
    const lamp = lampAt(i, cell);

    for (let k = d.u32(0); k < PER_CELL; k++) {
      let row = nothing();
      let takes = d.f32(GROWS.plant);
      randf.seed3(d.vec3f(d.vec2f(cell), d.f32(k) + 1));
      // It stands on its lowest corner, so none of it hangs over a slope
      const low = surface.x - steep * 0.42;
      if (lot) {
        takes = GROWS.building;
        let district = std.select(d.u32(0), 3, perlin2d.sample(d.vec2f(cell) * 0.11 + 11.7) > 0.16);
        if (paved)
          district = std.select(d.u32(1), 2, here.site.centre > TOWERING && randf.sample() < 0.45);
        const kinds = DISTRICTS.$[district];
        if (k === 0 && since > randf.sample() * WAITS.building && low > surface.w) {
          row.model = kinds.x + (d.u32(randf.sample() * d.f32(kinds.y)) % kinds.y);
          row.position = d.vec3f(at.x, low + std.select(d.f32(0), 0.027, paved), at.y);
          row.yaw = d.f32(side) * (Math.PI / 2);
          row.tint = d.vec3f(ROOFS.$[d.u32(randf.sample() * 6) % 6]);
          row.size = 1;
        }
      } else if (open && wet) {
        const deep = surface.w - surface.x > 0.5 && land.land.$[i].warmth > -0.4;
        if (k === 0 && deep && randf.sample() < 0.008 && here.site.kind !== 0) {
          row.model = pair(SLOOP, randf.sample() > 0.5);
          row.position = d.vec3f(at.x, surface.w, at.y);
          row.yaw = randf.sample() * Math.PI * 2;
          row.tint = d.vec3f(1);
          row.size = 1;
        }
      } else if (open && !paved && !sown && since > randf.sample() * WAITS.plant) {
        row = plantOn(cell, i, surface, steep, k === 0);
        const foot = relief.surfaceIn(cell, row.position.xz + 0.5).x;
        row.position = d.vec3f(at.x + row.position.x, foot, at.y + row.position.z);
      } else if (k === 0 && lamp.z > 0) {
        // Its arm hangs over the road
        row.model = LAMP;
        const foot = relief.surfaceIn(cell, lamp.xy + 0.5).x;
        row.position = d.vec3f(at.x + lamp.x, foot, at.y + lamp.y);
        row.yaw = d.f32(std.select(d.u32(2), 3, lamp.x !== 0)) * (Math.PI / 2);
        row.tint = d.vec3f(1);
        row.size = 1;
      }

      // Moves on towards what is wanted: what is there shrinks first if that is another
      const slot = i * PER_CELL + k;
      const was = Piece(rows.$[slot]);
      let next = Piece(row);
      next.grown = std.min(was.grown + now.$.dt / takes, 1);
      const same = std.distance(was.position.xz, row.position.xz) <= 0.01 && was.yaw === row.yaw;
      if (was.model !== row.model || !same) {
        next = Piece(was);
        next.grown = was.grown - now.$.dt / GOES;
        if (was.model >= NOTHING || next.grown <= 0) {
          next = Piece(row);
          next.grown = 0;
        }
      }
      // It rides the ground, whether it is coming or going
      next.moved = d.vec3f(0, surface.x - surface.y + here.height - here.was, 0);
      if (next.model < NOTHING && next.model !== row.model) next.position.y += next.moved.y;
      // It grows past its size and settles back, and buildings rise more than they widen
      const u = std.max(next.grown, 0) - 1;
      const tall = 1 + u * u * (2.6 * u + 1.6);
      next.up = next.size * tall;
      next.across =
        next.size * std.select(tall, std.min(next.grown, 1) * 0.3 + 0.7, isBuilding(next.model));
      rows.$[slot] = Piece(next);
    }
  });

  return {
    buffer,
    crops: cropsBuffer,
    initAsync: lay.initAsync,
    /** Moves every piece on by a frame. */
    step: lay.run,
    reset() {
      for (const made of [buffer, cropsBuffer]) made.clear();
    },
    destroy() {
      for (const made of [buffer, cropsBuffer]) made.destroy();
    },
  };
}
