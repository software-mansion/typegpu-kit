// What stands where: each cell's tile as it turns, bends and rises, a building on the lots beside
// its roads, and plants on the rest. Every piece keeps its own size, so whatever changes shrinks
// away and what takes its place grows in

import { srgbToLinear } from '@typegpu/color';
import { perlin2d, randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import type { Model } from '../models.ts';
import { lampOf } from './glow.ts';
import { CELLS, STEPS, type Grid } from './grid.ts';
import { WET, type Ground } from './land.ts';
import { MAX_VARIANTS } from './options.ts';
import { CROPS } from './palette.ts';
import { modelOf, NOTHING, nothing, Piece } from './piece.ts';
import type { Relief } from './relief.ts';
import { SIDES, type Rules } from './rules.ts';
import { GUESS, PAVED as IS_PAVED, TURNS, type Display } from './shown.ts';
import { BUILDINGS, MODELS, PAVED, type ModelName, type TileName } from './tiles.ts';

/** Things that stand on a cell, at most. Their rows follow those of all the tiles. */
export const PER_CELL = 2;

/** Seconds a piece takes to go, and a plant, a crop and a building to grow. */
const GOES = 0.25;
const GROWS = { plant: 0.5, crop: 0.8, building: 0.7 };
/** Seconds after its road that a building starts, at most, and a plant. */
const WAITS = { building: 1.6, plant: 0.5 };
/** Seconds after the last tile has changed until nothing but the cars moves. */
export const GROWN = WAITS.building + GROWS.building + GOES;

/** Noise cells per map cell of the districts and of where leaves turn. */
const DISTRICTS = 0.11;
const AUTUMN = 0.045;
/** How far from the middle of its cell a plant strays. */
const STRAY = 0.34;
/** How near a town's centre towers stand, from 0 to 1. */
const TOWERING = 0.62;
/** The height of paved ground over the rest, and how far a building stands back from its lot's edge. */
const PAVEMENT = 0.027;
const SETBACK = 0.05;
/** Cells a field is long and wide. */
const FIELD = d.vec2f(5, 3);
/** How far a lot may slope, in tiles. */
const LEVEL = 0.5;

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
/** Leaves from green to red, then pines, and what the frost leaves of either. */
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

/** Rises past 1 and settles there, from 0 to 1. */
const overshoot = (t: number) => {
  'use gpu';
  const u = t - 1;
  return 1 + u * u * (2.6 * u + 1.6);
};

/** The angle of a card that has turned that far: the old one leaves, and the new one arrives. */
const angleOf = (turn: number, arrives: boolean) => {
  'use gpu';
  const eased = std.smoothstep(0, 1, turn);
  return (eased - std.select(d.f32(0), 1, arrives)) * Math.PI;
};

/** The first model of each district and how many it has. */
const districtOf = (names: readonly ModelName[]) => ({
  first: modelOf(names[0]),
  count: names.length,
});
const houses = districtOf(BUILDINGS.houses);
const shops = districtOf(BUILDINGS.shops);
const towers = districtOf(BUILDINGS.towers);
const factories = districtOf(BUILDINGS.works);
const TREE = modelOf('tree');
const PINES = modelOf('tree-pine');
const TUFTS = modelOf('grass');
const ROCKS = modelOf('rocks');
const CACTUS = modelOf('cactus');
const PALM = modelOf('palm');
const LAMP = modelOf('lamp');
const WINDMILL = modelOf('windmill');
const TENT = modelOf('tent');
const SLOOP = modelOf('sloop');
/** Whether a model is a building, which all follow each other. */
export const isBuilding = (model: number) => {
  'use gpu';
  return model >= houses.first && model < LAMP;
};

/** A building on a lot that faces `side`. */
const buildingOn = (cell: d.v2i, side: number, centre: number, paved: boolean) => {
  'use gpu';
  const industry = perlin2d.sample(d.vec2f(cell) * DISTRICTS + 11.7);
  let first = d.u32(houses.first);
  let count = d.u32(houses.count);
  if (paved) {
    const tall = centre > TOWERING && randf.sample() < 0.45;
    first = std.select(d.u32(shops.first), d.u32(towers.first), tall);
    count = std.select(d.u32(shops.count), d.u32(towers.count), tall);
  } else if (industry > 0.16) {
    first = d.u32(factories.first);
    count = d.u32(factories.count);
  }
  const row = nothing();
  row.model = first + (d.u32(randf.sample() * d.f32(count)) % count);
  row.yaw = d.f32(side) * (Math.PI / 2);
  row.tint = d.vec3f(ROOFS.$[d.u32(randf.sample() * 6) % 6]);
  row.size = 1;
  return row;
};

export interface LayingOptions {
  readonly grid: Grid;
  readonly rules: Rules;
  readonly land: Ground;
  readonly display: Display;
  readonly relief: Relief;
  readonly models: Readonly<Record<ModelName, Pick<Model, 'meshes'>>>;
}

export function createLaying(
  root: TgpuRoot,
  { grid, rules, land, display, relief, models }: LayingOptions,
) {
  /** Each variant's model, its quarter turns, and its model where the ground is paved. */
  const looks = root.createReadonly(
    d.arrayOf(d.vec3u, MAX_VARIANTS),
    Array.from({ length: MAX_VARIANTS }, (_, i) => {
      const variant = rules.variants[i];
      if (!variant) return d.vec3u();
      const { tile, turn } = variant;
      const paved: Partial<Record<TileName, ModelName>> = PAVED;
      return d.vec3u(modelOf(tile), turn, modelOf(paved[tile] ?? tile));
    }),
  );
  /** How far each model reaches forwards and back, from its middle. */
  const depths = root.createReadonly(
    d.arrayOf(d.f32, MODELS.length),
    MODELS.map((name) =>
      models[name].meshes[0].positions.reduce(
        (most, v, i) => (i % 3 === 2 ? Math.max(most, Math.abs(v)) : most),
        0,
      ),
    ),
  );

  const buffer = root
    .createBuffer(d.arrayOf(Piece, CELLS * (1 + PER_CELL)))
    .$usage('storage')
    .$name('pieces');
  const rows = buffer.as('mutable');
  const { now } = grid;
  const { shown } = display;
  const lampAt = lampOf(display);

  /** The side of a cell that an open road lies beside, or `SIDES`. */
  const frontOf = (cell: d.v2i, first: number) => {
    'use gpu';
    for (let k = d.u32(0); k < SIDES; k++) {
      const side = (first + k) & 3;
      const beside = cell + STEPS.$[side];
      if (grid.inside(beside) && display.openAt(grid.indexOf(beside)) !== 0) return side;
    }
    return d.u32(SIDES);
  };

  /** A tree, tuft or rock for the climate, or now and then a windmill or a tent. */
  const plantOn = (cell: d.v2i, i: number, surface: d.v4f, steep: number, nth: number) => {
    'use gpu';
    const here = land.land.$[i];
    const cold = here.warmth < -0.34;
    const hot = here.warmth > 0.42;
    const town = shown.$[i].town;
    const row = nothing();
    const chance = randf.sample();
    const rare = randf.sample();
    const kind = randf.sample();
    const stray = (d.vec2f(randf.sample(), randf.sample()) * 2 - 1) * STRAY;
    row.yaw = randf.sample() * Math.PI * 2;
    row.size = std.mix(0.65, 1.1, randf.sample());
    row.position = d.vec3f(stray.x, 0, stray.y);
    if (nth === 0 && town < 0.05 && rare < 0.008 && steep < 0.25) {
      row.model = std.select(d.u32(TENT), d.u32(WINDMILL), surface.x > 2.2);
      row.size = 1;
      row.position = d.vec3f();
      row.tint = d.vec3f(1);
      return row;
    }

    // Trees thin out uphill and in the heat, and stop at the snow
    const line = 1 - std.smoothstep(3.4, 5.2, surface.x - here.warmth * 2);
    let wooded = std.saturate(here.woods * 0.8 + 0.12 - town * 0.9) * line;
    if (hot) wooded = wooded * 0.18 + 0.03;
    if (steep > 1.1) return nothing();
    const damp = surface.x - surface.w < 0.45;
    if (chance < wooded || (hot && damp && chance < 0.4)) {
      const autumn = perlin2d.sample(d.vec2f(cell) * AUTUMN + 61.3) * 2.6 + kind * 0.5 - 0.15;
      const leaf = d.u32(std.saturate(autumn) * 5.99);
      row.model = TREE + std.select(d.u32(0), 1, kind > 0.55);
      row.tint = d.vec3f(LEAVES.$[std.max(leaf, d.u32(kind * 2.99))]);
      const piney = cold || std.saturate(surface.x * 0.22 - 0.35 - here.warmth * 0.6) > kind;
      if (hot) {
        row.model =
          std.select(d.u32(CACTUS), d.u32(PALM), damp) + std.select(d.u32(0), 1, kind > 0.5);
        row.tint = d.vec3f(1);
      } else if (piney) {
        row.model = PINES + std.select(d.u32(0), 1, kind > 0.4);
        const frost = std.smoothstep(-0.3, -0.6, here.warmth) * 0.8;
        const high = std.smoothstep(2.8, 4.6, surface.x) * 0.6;
        row.tint = std.mix(PINE, FROST, std.max(frost, high) * (0.6 + rare * 0.4));
      }
      return row;
    }
    if (chance > 0.92 && !cold) {
      const rocky = hot || kind > 0.88 || steep > 0.6;
      row.model = std.select(d.u32(TUFTS), d.u32(ROCKS), rocky);
      row.tint = d.vec3f(TUFT);
      if (rocky) {
        row.tint = std.mix(GRANITE, SANDSTONE, std.smoothstep(0, 0.5, here.warmth));
        row.size *= 0.35 + rare * 0.55;
      }
      return row;
    }
    return nothing();
  };

  /** Moves a row on by a frame towards `wanted`: what is there shrinks first if that is another. */
  const towards = (was: d.Infer<typeof Piece>, wanted: d.Infer<typeof Piece>, takes: number) => {
    'use gpu';
    const step = now.$.dt;
    const apart = std.distance(was.position.xz, wanted.position.xz) > 0.01;
    if (was.model === wanted.model && !apart && was.yaw === wanted.yaw) {
      const row = Piece(wanted);
      row.grown = std.min(was.grown + step / takes, 1);
      return row;
    }
    const row = Piece(was);
    row.grown = was.grown - step / GOES;
    if (was.model < NOTHING && row.grown > 0) return row;
    const next = Piece(wanted);
    next.grown = 0;
    return next;
  };

  const lay = grid.kernel('lay pieces', (i) => {
    'use gpu';
    const cell = grid.cellAt(i);
    const at = grid.worldAt(d.vec2f(cell) + 0.5);
    const here = shown.$[i];
    const variant = here.look & 255;
    const paved = (here.look & IS_PAVED) !== 0;
    const look = looks.$[variant];
    const surface = relief.surfaceIn(cell, d.vec2f(0.5));
    const slope = relief.slopeIn(cell, d.vec2f(0.5));
    const steep = std.length(slope);
    const steady = here.look === here.next && here.at >= 0;
    const open = steady && variant === 0;
    const wet = (here.kind & WET) !== 0 || surface.w > surface.x + 0.02;

    // Fields lie in strips around the towns, each of one crop
    const strip = std.floor(d.f32(cell.y) / FIELD.y);
    randf.seed2(d.vec2f(strip, 7.7));
    const field = d.vec2f(std.floor((d.f32(cell.x) + randf.sample() * FIELD.x) / FIELD.x), strip);
    randf.seed2(field + 0.37);
    const crop = d.u32(randf.sample() * (CROPS + 0.99));
    const runs = std.select(d.f32(0), 1, randf.sample() > 0.5);
    const sown = open && !paved && !wet && crop > 0 && here.farm > 0.5 && steep < 0.45;

    const tile = Piece();
    const before = Piece(rows.$[i]);
    tile.position = d.vec3f(at.x, surface.x, at.y);
    tile.model = std.select(look.x, look.z, paved);
    tile.yaw = d.f32(look.y) * (Math.PI / 2);
    tile.grown = std.select(d.f32(1), 0 - d.f32(here.yours), (here.look & GUESS) !== 0);
    tile.size = steep;
    // How high its deck is, and how it turns over, now and a frame ago
    tile.up = here.height;
    tile.across = before.up;
    const arrives = here.turn >= 0.5;
    tile.pitch = angleOf(here.turn, arrives);
    tile.moved = d.vec3f(angleOf(here.turn - now.$.dt / TURNS, arrives), d.f32(here.side), 0);
    tile.tint = d.vec3f(before.tint);
    const step = now.$.dt / GROWS.crop;
    if (sown && before.tint.x === d.f32(crop) && before.tint.y === runs) {
      tile.tint.z = std.min(before.tint.z + step, 1);
    } else {
      tile.tint.z = std.max(before.tint.z - step * 2, 0);
      if (tile.tint.z <= 0) tile.tint = d.vec3f(d.f32(crop), runs, 0);
    }
    rows.$[i] = Piece(tile);

    const lamp = lampAt(i, cell);
    randf.seed2(d.vec2f(cell) + 0.71);
    let side = d.u32(SIDES);
    if (open && !wet && steep < LEVEL) side = frontOf(cell, d.u32(randf.sample() * 4));
    const wanted = std.mix(d.f32(0.07), 0.94, std.sqrt(here.town));
    const lot = side < SIDES && randf.sample() < wanted;
    const since = now.$.time - here.at;

    for (let k = d.u32(0); k < PER_CELL; k++) {
      const slot = CELLS + i * PER_CELL + k;
      let row = nothing();
      let takes = d.f32(GROWS.plant);
      randf.seed3(d.vec3f(d.vec2f(cell), d.f32(k) + 1));
      if (lot) {
        const waits = randf.sample() * WAITS.building;
        const built = buildingOn(cell, side, here.centre, paved);
        // It stands on its lowest corner, so none of it hangs over a slope
        const low = std.min(
          std.min(relief.surfaceIn(cell, d.vec2f(0.2)).x, relief.surfaceIn(cell, d.vec2f(0.8)).x),
          std.min(
            relief.surfaceIn(cell, d.vec2f(0.2, 0.8)).x,
            relief.surfaceIn(cell, d.vec2f(0.8, 0.2)).x,
          ),
        );
        if (k === 0 && since > waits && low > surface.w) {
          const front = d.vec2f(STEPS.$[side]) * (0.5 - SETBACK - depths.$[built.model]);
          row = Piece(built);
          row.position = d.vec3f(
            at.x + front.x,
            low + std.select(d.f32(0), PAVEMENT, paved),
            at.y + front.y,
          );
        }
        takes = GROWS.building;
      } else if (open && wet) {
        const deep = surface.w - surface.x > 0.5;
        const berth = randf.sample();
        if (k === 0 && deep && berth < 0.008 && here.kind !== 0 && land.land.$[i].warmth > -0.4) {
          row.model = SLOOP + std.select(d.u32(0), 1, randf.sample() > 0.5);
          row.position = d.vec3f(at.x, surface.w, at.y);
          row.yaw = randf.sample() * Math.PI * 2;
          row.tint = d.vec3f(1);
          row.size = 1;
        }
      } else if (open && !paved && !sown && since > randf.sample() * WAITS.plant) {
        row = plantOn(cell, i, surface, steep, k);
        const stood = at + row.position.xz;
        const foot = relief.surfaceIn(cell, row.position.xz + 0.5).x;
        row.position = d.vec3f(stood.x, foot, stood.y);
      } else if (k === 0 && lamp.z > 0) {
        // Its arm hangs over the road
        const kerb = std.select(d.u32(0), 1, lamp.x !== 0);
        row.model = LAMP;
        row.position = d.vec3f(
          at.x + lamp.x,
          relief.surfaceIn(cell, lamp.xy + 0.5).x,
          at.y + lamp.y,
        );
        row.yaw = d.f32((kerb + 2) & 3) * (Math.PI / 2);
        row.tint = d.vec3f(1);
        row.size = 1;
      }
      const was = Piece(rows.$[slot]);
      const next = towards(was, row, takes);
      // It rides the ground, whether it is coming or going
      next.moved = d.vec3f(0, surface.x - surface.y + tile.up - tile.across, 0);
      if (next.model < NOTHING && next.model !== row.model) next.position.y += next.moved.y;
      const tall = overshoot(std.max(next.grown, 0));
      next.across =
        next.size * std.select(tall, std.min(next.grown, 1) * 0.3 + 0.7, isBuilding(next.model));
      next.up = next.size * tall;
      rows.$[slot] = Piece(next);
    }
  });

  return {
    buffer,
    initAsync: lay.initAsync,
    /** Moves every piece on by a frame. */
    step: lay.run,
    reset: () => buffer.clear(),
    destroy() {
      for (const made of [buffer, looks.buffer, depths.buffer]) made.destroy();
    },
  };
}
