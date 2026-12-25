// The ground: each cell's tile bent to the relief, and the deck of cards under undecided cells

import { cameras, lists, meshPool, passes } from '@typegpu/kit';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import type { Aim } from './aim.ts';
import { CELLS, STEPS, type Grid } from './grid.ts';
import {
  BORDER,
  dusk,
  faceOf,
  groundAt,
  hex,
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
import { ago, around, drawnFrom, modelOf, quarterTurn, SLAB, THIN, type Pool } from './piece.ts';
import type { Relief } from './relief.ts';
import { ALL_DRY, GROUND, MAY_RIVER, VARIANTS } from './rules.ts';
import { CARD, GUESS, PAVED, type Display } from './shown.ts';
import { GROUNDS, MESHES, PAVED_TILES } from './tiles.ts';

const CUT = 0.93;
const LOOKS = tgpu.const(
  d.arrayOf(d.vec3u, VARIANTS.length),
  VARIANTS.map(({ tile, turn }) => d.vec3u(modelOf(tile), turn, modelOf(PAVED_TILES[tile]))),
);

const TileCorner = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  normal: d.vec3f,
  state: d.vec4f,
  paint: d.u32,
  share: d.vec3f,
});
const DeckCorner = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  normal: d.vec3f,
  rise: d.f32,
  cuts: d.vec2f,
});
export interface GroundOptions {
  readonly pool: Pool;
  readonly draws: readonly meshPool.Mesh[];
  readonly grid: Grid;
  readonly aim: Aim;
  readonly display: Display;
  readonly relief: Relief;
  readonly seen: (position: d.v3f) => boolean;
  readonly cells: () => number;
}

export function createGround(root: TgpuRoot, options: GroundOptions) {
  const { pool, draws, grid, aim, display, relief, seen, cells } = options;
  const { shown } = display;

  /** Lift over relief (`level * dry`), flip angle, sin-tip and card looseness for cell `i`. */
  const cardOf = (i: number, middle: d.v4f) => {
    'use gpu';
    const here = shown.$[i];
    const flip = display.flipAt(i);
    const angle = std.mix(flip.x, flip.y, ago.$);
    const tipped = std.abs(std.sin(angle));
    const level = std.mix(here.height, here.was, ago.$);
    const dry = 1 - std.saturate((middle.w - middle.x) * 12);
    return d.vec4f(level * dry, angle, tipped, std.saturate(std.max(level * 20, tipped * 4)));
  };

  const listOf = (name: string, alive: (i: number) => boolean) =>
    lists.create(
      root,
      { capacity: CELLS, span: cells, alive },
      {
        draws: draws.slice(0, GROUNDS.length),
        group: (i) => {
          'use gpu';
          const look = LOOKS.$[shown.$[i].look & 255];
          return std.select(look.x, look.z, (shown.$[i].look & PAVED) !== 0);
        },
        label: `ground ${name}`,
      },
    );
  const visible = listOf('shown', (i) => {
    'use gpu';
    const cell = grid.cellAt(i);
    const at = grid.worldAt(d.vec2f(cell) + 0.5);
    return seen(d.vec3f(at.x, relief.surfaceIn(cell, d.vec2f(0.5)).x, at.y));
  });
  const casting = listOf('casting', (i) => {
    'use gpu';
    const h = shown.$[i];
    const steep = relief.steepIn(grid.cellAt(i)) > 0.15;
    return (h.look & 255) !== 0 || h.height > 0.02 || display.flipAt(i).x !== 0 || steep;
  });
  const lifted = (i: number) => {
    'use gpu';
    return shown.$[i].height > 0 || display.flipAt(i).x !== 0;
  };
  const raised = lists.create(
    root,
    { capacity: CELLS, span: cells, alive: lifted },
    { draws: [draws[MESHES.indexOf('deck')]], label: 'decks' },
  );

  const tilesOf = (
    label: string,
    listed: lists.Lists<lists.Draws>,
  ): passes.Drawing<d.Infer<typeof TileCorner>> =>
    passes
      .drawing({
        label,
        primitive: { cullMode: 'back' },
        Vertex: TileCorner,
        at: (vertexIndex, instanceIndex) => {
          'use gpu';
          const i = listed.slot(pool.extra.draw(vertexIndex), instanceIndex);
          const here = shown.$[i];
          const cell = grid.cellAt(i);
          const v = meshPool.vertexAt(vertexIndex);
          const turn = LOOKS.$[here.look & 255].y;
          const local = quarterTurn(v.position, turn);
          const share = std.saturate(local.xz + 0.5);
          const surface = relief.surfaceIn(cell, share);
          const middle = relief.surfaceIn(cell, d.vec2f(0.5));
          const card = cardOf(i, middle);
          const away = d.vec2f(STEPS.$[here.side & 3]);
          const axis = d.vec3f(-away.y, 0, away.x);
          const flat = local.xz * std.mix(d.f32(1), CUT, card.w);
          const pt = d.vec3f(flat.x, std.max(v.position.y, THIN * card.w) - GROUND, flat.y);
          const h = std.mix(surface.xy, middle.xy, card.z);
          const at = grid.worldAt(d.vec2f(cell) + 0.5);
          const world =
            d.vec3f(at.x, std.mix(h.x, h.y, ago.$) + card.x + card.z * 0.5, at.y) +
            around(pt, axis, card.y);
          const n = quarterTurn(v.normal, turn);
          const slope = relief.leanIn(cell, share) * (n.y * (1 - card.z));
          const leant = std.normalize(n - d.vec3f(slope.x, 0, slope.y));
          const guess = std.select(d.f32(0), 1 + d.f32(here.yours), (here.look & GUESS) !== 0);
          const sown =
            here.look === here.next &&
            here.at >= 0 &&
            (here.look & d.u32(255 | PAVED)) === 0 &&
            here.site.farm > 0.5 &&
            middle.w <= middle.x + 0.02;
          const farm = std.select(d.f32(0), std.saturate((grid.now.$.time - here.at) / 0.8), sown);
          return TileCorner({
            position: cameras.toClip(world),
            world,
            normal: around(leant, axis, card.y),
            state: d.vec4f(guess, surface.z, surface.x - surface.w, farm),
            paint: std.select(pool.extra.paint(vertexIndex), UNDERSIDE, v.normal.y < -0.5),
            share: d.vec3f(share, leant.y),
          });
        },
        pixelOf: (c) => {
          'use gpu';
          const wide = std.fwidth(c.world.xz);
          const kind = kindOf(c.paint);
          const bank = std.abs(c.normal.y) < 0.15;
          const liftY = std.select(std.select(d.f32(0), 1, bank), 1.4, kind === KIND.back);
          const normal = std.normalize(c.normal + d.vec3f(0, liftY, 0));
          let ground = d.vec3f();
          if (kind === KIND.ground) {
            const up = std.select(c.share.z, 1, bank);
            ground = groundAt(c.world, wide, up, c.state.yzw, grid.cellsAt(c.world.xz));
          }
          let light = d.vec3f();
          if (c.state.x > 0.5 || kind === KIND.back) {
            const face = faceOf(kind, c.share.xy, std.mix(hex('#f7efdf'), ground, 0.4));
            const rim =
              std.smoothstep(BORDER * 1.9, BORDER * 1.6, face.w) *
              std.smoothstep(0.3, 0.6, normal.y);
            const shaded = lit(face.xyz, 0.7, c.world, normal, d.f32(1));
            light =
              std.mix(shaded, RIM, rim * std.saturate(c.state.x - 1)) +
              SHINE.$[kind] * (dusk.$ * (0.45 + std.max(normal.y, 0) * 0.55));
          } else if (kind === KIND.river) {
            light = waterLit(c.world, normal, RIVER_DEPTH, d.f32(1), c.state.y);
          } else {
            const sw = SWATCHES.$[c.paint & 15];
            const g = kind === KIND.ground;
            light =
              lit(
                std.select(sw.xyz, ground, g),
                std.select(sw.w, 0.92, g),
                c.world,
                normal,
                d.f32(1),
              ) * shade.$;
          }
          const ring = aim.markAt(c.world.xz, std.saturate(2 - c.state.x));
          return d.vec4f(std.mix(light, d.vec3f(1.6), ring), 1);
        },
        draw(pass) {
          pass.setIndexBuffer(pool.indices, 'uint32');
          for (const group of listed.groups) group.draw(pass);
        },
      })
      .pipe(drawnFrom(pool));

  const decks = passes
    .drawing({
      label: 'decks',
      primitive: { cullMode: 'back' },
      Vertex: DeckCorner,
      at: (vertexIndex, instanceIndex) => {
        'use gpu';
        const i = raised.slot(d.u32(0), instanceIndex);
        const v = meshPool.vertexAt(vertexIndex);
        const cell = grid.cellAt(i);
        const surface = relief.surfaceIn(cell, v.position.xz + 0.5);
        const card = cardOf(i, relief.surfaceIn(cell, d.vec2f(0.5)));
        const bed = v.position.y < -0.5;
        const local = v.position.xz * std.select(std.mix(d.f32(1), CUT, card.w) * 0.988, 1, bed);
        const rise = std.select(std.mix(d.f32(-0.2), card.x - SLAB, v.position.y), -0.05, bed);
        const at = grid.worldAt(d.vec2f(cell) + 0.5);
        const world = d.vec3f(
          at.x + local.x,
          std.mix(surface.x, surface.y, ago.$) + rise,
          at.y + local.y,
        );
        const opt = shown.$[i].options;
        const mayRiver = (opt & MAY_RIVER) !== 0;
        const dryOnly = !mayRiver && shown.$[i].site.rivers === 0;
        const riverOnly = !mayRiver && !dryOnly;
        const plain = std.select(d.f32(opt & 1), 0, riverOnly);
        const roads = std.select(d.f32(std.countOneBits(opt & d.u32(ALL_DRY ^ 1))), 0, riverOnly);
        const cuts = d.vec2f(
          std.select(plain, 1e6, dryOnly && roads === 0),
          std.select(plain + roads, 1e6, dryOnly),
        );
        return DeckCorner({ position: cameras.toClip(world), world, normal: v.normal, rise, cuts });
      },
      pixelOf: (c) => {
        'use gpu';
        const card = c.rise / CARD;
        const sharp = std.saturate(1.6 - std.fwidth(card) * 3.2);
        let color = std.select(INK.$[KIND.back], hex('#8a6a4d'), c.rise < 0);
        let shine = d.vec3f();
        if (c.normal.y < 0.5 && c.rise >= 0) {
          const idx = std.floor(card);
          let kind = d.u32(KIND.river);
          if (idx < c.cuts.y) kind = KIND.road;
          if (idx < c.cuts.x) kind = KIND.ground;
          const part = std.fract(card);
          const gap = std.smoothstep(0.34, 0.1, std.min(part, 1 - part)) * sharp;
          color = std.mix(INK.$[kind], hex('#f7efdf'), 0.18 + gap * 0.82);
          shine = SHINE.$[kind] * ((1 - gap) * 0.35);
        }
        return d.vec4f(lit(color, 0.8, c.world, c.normal, d.f32(1)) + shine * dusk.$, 1);
      },
      draw(pass) {
        pass.setIndexBuffer(pool.indices, 'uint32');
        raised.groups[0].draw(pass);
      },
    })
    .pipe(drawnFrom(pool));

  return {
    tiles: tilesOf('ground shown', visible),
    casters: tilesOf('ground casting', casting),
    decks,
    culled: [visible],
    settled: [casting, raised],
  };
}
