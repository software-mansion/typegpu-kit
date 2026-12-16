// The ground: each cell's tile, bent to the land, and the deck of cards it stands on while it is
// undecided. Both draw straight from what each cell shows

import { cameras, liveLists, meshPool, passes } from '@typegpu/kit';
import { srgbToLinear } from '@typegpu/color';
import { d, std, tgpu, type StorageFlag, type TgpuBuffer, type TgpuRoot } from 'typegpu';
import type { Aim } from './aim.ts';
import { CELLS, STEPS, type Grid } from './grid.ts';
import { countIn, optionOf } from './options.ts';
import {
  BORDER,
  CARDBOARD,
  dusk,
  faceOf,
  groundAt,
  INK,
  KIND,
  kindOf,
  lit,
  RIM,
  RIVER_DEPTH,
  shade,
  SHINE,
  SWATCHES,
  UNDERSIDE,
  waterLit,
} from './palette.ts';
import { ago, around, drawnFrom, modelOf, SLAB, THIN, turned, type Pool } from './piece.ts';
import type { Relief } from './relief.ts';
import { GROUND, riversOf, roadsOf, VARIANTS } from './rules.ts';
import { CARD, GUESS, PAVED, type Display } from './shown.ts';
import { GROUNDS, MESHES, PAVED_TILES } from './tiles.ts';

/** How wide a card is that isn't part of the ground yet. */
const CUT = 0.93;
/** How far a deck reaches into the ground, so that none hangs over a slope. */
const ROOT = 0.2;
/** How deep the earth lies under a deck, which shows in the gap between two, and its colour. */
const EARTH_DEPTH = 0.05;
const EARTH = srgbToLinear(d.vec3f(0.54, 0.416, 0.3));

/** Each variant's model, its quarter turns, and its model where the ground is paved. */
const LOOKS = tgpu.const(
  d.arrayOf(d.vec3u, VARIANTS.length),
  VARIANTS.map(({ tile, turn }) => d.vec3u(modelOf(tile), turn, modelOf(PAVED_TILES[tile]))),
);

/** From 0 for a tile in the ground to 1 for a card, on a deck `level` high or `tipped` over. */
const looseAt = (level: number, tipped: number) => {
  'use gpu';
  return std.saturate(std.max(level * 20, tipped * 4));
};

/** What the card `nth` from the bottom of a deck shows: open ground, a road or a river. */
const kindOfCard = (left: d.v2u, nth: number) => {
  'use gpu';
  const variant = optionOf(left, std.min(nth, countIn(left) - 1));
  if (riversOf(variant) !== 0) return d.u32(KIND.river);
  return std.select(d.u32(KIND.ground), KIND.road, roadsOf(variant) !== 0);
};

const TileCorner = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  normal: d.vec3f,
  crop: d.vec3f,
  /** 1 for a guess and 2 for one under the pointer, its warmth, and its height over the water nearby. */
  state: d.vec3f,
  paint: d.u32,
  /** Where in its tile it is, and how much its ground faces up once it lies flat. */
  share: d.vec3f,
});
const DeckCorner = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  normal: d.vec3f,
  /** How far up the deck it is, in tiles. */
  rise: d.f32,
  /** The cards in it, as bits. */
  options: d.vec2u,
});
const Seen = d.struct({ color: d.vec4f });

export interface GroundOptions {
  readonly pool: Pool;
  /** The pool's meshes, in the order of `MESHES`. */
  readonly draws: readonly meshPool.Mesh[];
  readonly grid: Grid;
  readonly aim: Aim;
  readonly display: Display;
  readonly relief: Relief;
  readonly crops: TgpuBuffer<d.WgslArray<d.Vec3f>> & StorageFlag;
  /** Whether the camera sees a point. */
  readonly seen: (position: d.v3f) => boolean;
  /** How many cells the map has now. */
  readonly cells: () => number;
}

export function createGround(root: TgpuRoot, options: GroundOptions) {
  const { pool, draws, grid, aim, display, relief, seen, cells } = options;
  const { shown } = display;
  const crops = options.crops.as('readonly');
  const middleOf = (i: number) => {
    'use gpu';
    return grid.worldAt(d.vec2f(grid.cellAt(i)) + 0.5);
  };

  /** The tiles of the cells that are `alive`, each drawn with its model. */
  const listOf = (name: string, alive: (i: number) => boolean) =>
    liveLists.create(root, {
      capacity: CELLS,
      draws: draws.slice(0, GROUNDS.length),
      span: cells,
      group: (i) => {
        'use gpu';
        const look = LOOKS.$[shown.$[i].look & 255];
        return std.select(look.x, look.z, (shown.$[i].look & PAVED) !== 0);
      },
      alive,
      label: `ground ${name}`,
    });
  const visible = listOf('shown', (i) => {
    'use gpu';
    const at = middleOf(i);
    return seen(d.vec3f(at.x, relief.surfaceIn(grid.cellAt(i), d.vec2f(0.5)).x, at.y));
  });
  // Flat ground casts no shadow on others
  const casting = listOf('casting', (i) => {
    'use gpu';
    const here = shown.$[i];
    const flat = (here.look & 255) === 0;
    const steep = relief.steepIn(grid.cellAt(i));
    return !flat || steep > 0.15 || here.height > 0.02 || display.flipAt(i).x !== 0;
  });
  const raised = liveLists.create(root, {
    capacity: CELLS,
    draws: [draws[MESHES.indexOf('deck')]],
    span: cells,
    alive: (i) => {
      'use gpu';
      return shown.$[i].height > 0 || display.flipAt(i).x !== 0;
    },
    label: 'decks',
  });

  /** Tiles bend to the ground. On a deck they are cards, which turn over towards a side. */
  const tilesOf = (
    label: string,
    lists: liveLists.LiveLists,
  ): passes.Drawing<typeof TileCorner, d.Infer<typeof Seen>> => ({
    ...drawnFrom(pool),
    label,
    Vertex: TileCorner,
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      const i = lists.slot(pool.extra.draw(vertexIndex), instanceIndex);
      const here = shown.$[i];
      const cell = grid.cellAt(i);
      const vertex = meshPool.vertexAt(vertexIndex);
      const yaw = d.f32(LOOKS.$[here.look & 255].y) * (Math.PI / 2);
      const local = turned(vertex.position, yaw);
      const share = std.saturate(local.xz + 0.5);
      const surface = relief.surfaceIn(cell, share);
      const middle = relief.surfaceIn(cell, d.vec2f(0.5));

      const flip = display.flipAt(i);
      const angle = std.mix(flip.x, flip.y, ago.$);
      const tipped = std.abs(std.sin(angle));
      const away = d.vec2f(STEPS.$[here.side & 3]);
      const axis = d.vec3f(-away.y, 0, away.x);
      const level = std.mix(here.height, here.was, ago.$);
      const loose = looseAt(level, tipped);
      // A card is narrower and thinner than the tile it turns into
      const flat = local.xz * std.mix(d.f32(1), CUT, loose);
      const placed = around(
        d.vec3f(flat.x, std.max(vertex.position.y, THIN * loose) - GROUND, flat.y),
        axis,
        angle,
      );
      const now = std.mix(surface.x, middle.x, tipped);
      const base = std.mix(now, std.mix(surface.y, middle.y, tipped), ago.$);
      // A lake's bed stays under it
      const dry = 1 - std.saturate((middle.w - middle.x) * 12);
      const at = middleOf(i);
      const world = d.vec3f(at.x, base + level * dry + tipped * 0.5, at.y) + placed;
      const n = turned(vertex.normal, yaw);
      const slope = relief.leanIn(cell, share) * (n.y * (1 - tipped));
      const leant = std.normalize(n - d.vec3f(slope.x, 0, slope.y));
      const guess = std.select(d.f32(0), 1 + d.f32(here.yours), (here.look & GUESS) !== 0);
      return TileCorner({
        position: cameras.toClip(world),
        world,
        normal: around(leant, axis, angle),
        crop: crops.$[i],
        state: d.vec3f(guess, surface.z, surface.x - surface.w),
        paint: std.select(pool.extra.paint(vertexIndex), UNDERSIDE, vertex.normal.y < -0.5),
        share: d.vec3f(share, leant.y),
      });
    },
    pixelOf: (corner) => {
      'use gpu';
      const world = corner.world;
      const wide = std.fwidth(world.xz);
      const kind = kindOf(corner.paint);
      // The banks of a river are walls of grass, which the ground around lights
      const bank = std.abs(corner.normal.y) < 0.15;
      let normal = std.normalize(corner.normal + d.vec3f(0, std.select(d.f32(0), 1, bank), 0));
      let ground = d.vec3f();
      if (kind === KIND.ground) {
        const upright = std.select(corner.share.z, 1, bank);
        ground = groundAt(world, wide, upright, corner.state.y, corner.state.z, corner.crop);
      }
      let light = d.vec3f();
      if (corner.state.x > 0.5 || kind === KIND.back) {
        // A card, out of the shade, which is for the land. Its back is lit from around, as thin
        // card is, and the rim of yours lights up
        if (kind === KIND.back) normal = std.normalize(corner.normal + d.vec3f(0, 1.4, 0));
        const face = faceOf(kind, corner.share.xy, std.mix(CARDBOARD, ground, 0.4));
        const rim =
          std.smoothstep(BORDER * 1.9, BORDER * 1.6, face.w) * std.smoothstep(0.3, 0.6, normal.y);
        light = std.mix(
          lit(face.xyz, 0.7, world, normal, d.f32(1)),
          RIM,
          rim * std.saturate(corner.state.x - 1),
        );
        light += SHINE.$[kind] * (dusk.$ * (0.45 + std.max(normal.y, 0) * 0.55));
      } else if (kind === KIND.river) {
        light = waterLit(world, normal, RIVER_DEPTH, d.f32(1), corner.state.y);
      } else {
        const swatch = SWATCHES.$[corner.paint & 15];
        const color = std.select(swatch.xyz, ground, kind === KIND.ground);
        light =
          lit(color, std.select(swatch.w, 0.92, kind === KIND.ground), world, normal, d.f32(1)) *
          shade.$;
      }
      // Yours has a rim of its own
      const frame = aim.frameAt(world.xz) * std.saturate(2 - corner.state.x);
      const ring = std.max(aim.ringAt(world.xz), frame);
      return Seen({ color: d.vec4f(std.mix(light, d.vec3f(1.6), ring), 1) });
    },
    draw(pass) {
      for (let group = 0; group < GROUNDS.length; group++) lists.draw(pass, group);
    },
  });

  /** The cards under the top one, as one box a cell. */
  const decks: passes.Drawing<typeof DeckCorner, d.Infer<typeof Seen>> = {
    ...drawnFrom(pool),
    label: 'decks',
    Vertex: DeckCorner,
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      const i = raised.slot(d.u32(0), instanceIndex);
      const here = shown.$[i];
      const vertex = meshPool.vertexAt(vertexIndex);
      const level = std.mix(here.height, here.was, ago.$);
      const flip = display.flipAt(i);
      const tipped = std.abs(std.sin(std.mix(flip.x, flip.y, ago.$)));
      // The bed is as wide as the cell, so that the beds of two decks meet, and the cards under the
      // top one a little narrower than it, so that no two walls lie in one plane
      const bed = vertex.position.y < -0.5;
      const cut = std.mix(d.f32(1), CUT, looseAt(level, tipped)) * 0.988;
      const local = vertex.position.xz * std.select(cut, 1, bed);
      const cell = grid.cellAt(i);
      // Bent to the ground as the tile on top is
      const surface = relief.surfaceIn(cell, vertex.position.xz + 0.5);
      const middle = relief.surfaceIn(cell, d.vec2f(0.5));
      const top = level * (1 - std.saturate((middle.w - middle.x) * 12)) - SLAB;
      const rise = std.select(std.mix(d.f32(-ROOT), top, vertex.position.y), -EARTH_DEPTH, bed);
      const at = middleOf(i);
      const world = d.vec3f(
        at.x + local.x,
        std.mix(surface.x, surface.y, ago.$) + rise,
        at.y + local.y,
      );
      return DeckCorner({
        position: cameras.toClip(world),
        world,
        normal: vertex.normal,
        rise,
        options: display.replay.optionsAt(i),
      });
    },
    pixelOf: (corner) => {
      'use gpu';
      const card = corner.rise / CARD;
      // The gaps between the cards go before they are finer than pixels
      const sharp = std.saturate(1.6 - std.fwidth(card) * 3.2);
      // Under the last card is the earth
      let color = std.select(INK.$[KIND.back], EARTH, corner.rise < 0);
      let shine = d.vec3f();
      if (corner.normal.y < 0.5 && corner.rise >= 0) {
        const kind = kindOfCard(corner.options, d.u32(card));
        const part = std.fract(card);
        const gap = std.smoothstep(0.34, 0.1, std.min(part, 1 - part)) * sharp;
        color = std.mix(std.mix(INK.$[kind], CARDBOARD, 0.18), CARDBOARD, gap);
        shine = SHINE.$[kind] * ((1 - gap) * 0.35);
      }
      const light = lit(color, 0.8, corner.world, corner.normal, d.f32(1)) + shine * dusk.$;
      return Seen({ color: d.vec4f(light, 1) });
    },
    draw: (pass) => raised.draw(pass, 0),
  };

  return {
    tiles: tilesOf('ground shown', visible),
    casters: tilesOf('ground casting', casting),
    decks,
    /** Lists what the camera sees, every frame. */
    culled: [visible],
    /** Lists the decks and what casts shadows, which change only with the map. */
    settled: [casting, raised],
  };
}
