// Draws what stands on the map via GPU-compacted indirect draw lists with distance LOD

import { cameras, lists, meshPool, passes, pipelines } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import {
  d,
  std,
  tgpu,
  type StorageFlag,
  type TgpuBuffer,
  type TgpuComputePass,
  type TgpuRenderCommands,
  type TgpuRoot,
} from 'typegpu';
import type { Model } from '../models.ts';
import type { Aim } from './aim.ts';
import { createCards } from './cards.ts';
import { createGlow } from './glow.ts';
import type { Grid } from './grid.ts';
import { createGround } from './ground.ts';
import type { Ground } from './land.ts';
import { createLaying, isBuilding, PER_CELL } from './lay.ts';
import { paintsOf } from './paint.ts';
import { dusk, lit, paintedWith, shade } from './palette.ts';
import { ago, drawnFrom, model, modelOf, NOTHING, Piece, type Looks } from './piece.ts';
import type { Relief } from './relief.ts';
import type { Display } from './shown.ts';
import { CARS, GROUNDS, MESHES, STANDING, type ModelName } from './tiles.ts';
import { createTraffic, FIRST_CAR, MOST_CARS } from './traffic.ts';

const AFAR2 = 60 * 60;
const FIRST_DRAWS = { things: GROUNDS.length, cars: GROUNDS.length + 2 * STANDING.length };

const Corner = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  normal: d.vec3f,
  color: d.vec4f,
  at: d.vec3f,
  facing: d.vec3f,
  shines: d.u32,
  seed: d.f32,
});
const SHINES = { nothing: 0, windows: 1, headlights: 2, lamp: 3 };
const WARM = d.vec3f(1, 0.62, 0.26);
const PALE = d.vec3f(0.85, 0.92, 1);

interface Kind {
  readonly label: string;
  readonly names: readonly ModelName[];
  readonly from: TgpuBuffer<d.WgslArray<typeof Piece>> & StorageFlag;
  readonly span: () => number;
}

interface Source {
  readonly label: string;
  readonly lists: lists.Lists<readonly lists.Draws[]>;
  readonly from: TgpuBuffer<d.WgslArray<typeof Piece>> & StorageFlag;
  readonly start: number;
  readonly draw: (pass: TgpuRenderCommands) => void;
}

export interface PiecesOptions {
  readonly models: Readonly<Record<(typeof MESHES)[number], Pick<Model, 'meshes'>>>;
  readonly grid: Grid;
  readonly land: Ground;
  readonly aim: Aim;
  readonly display: Display;
  readonly relief: Relief;
  readonly camera: cameras.View & cameras.CpuView;
}

export function createPieces(root: TgpuRoot, options: PiecesOptions) {
  const { models, grid, land, aim, display, relief, camera } = options;
  const pool = meshPool.create(root);
  const drawn = MESHES.map((name) => {
    const { colors, ...mesh } = models[name].meshes[0];
    return { mesh, paints: paintsOf(colors!) };
  });
  const { meshes: draws } = pool.add({ images: [], meshes: drawn.map(({ mesh }) => mesh) });
  const vertices = drawn.flatMap(({ paints }, draw) =>
    Array.from(paints, (paint) => d.vec2u(paint, draw)),
  );
  const looks: Looks = root.createReadonly(d.arrayOf(d.vec2u, vertices.length), vertices);

  const laying = createLaying(root, grid, land, display, relief);
  const carRows = root
    .createBuffer(d.arrayOf(Piece, MOST_CARS))
    .$usage('storage')
    .$name('car pieces');
  const traffic = createTraffic(root, { grid, display, relief, rows: carRows });
  const glow = createGlow(root, { grid, display, cars: carRows });
  const cards = createCards(root, { camera, pool, looks, meshOf: (tile) => draws[modelOf(tile)] });

  const seen = tgpu
    .fn(
      [d.vec3f],
      d.bool,
    )((position) => {
      'use gpu';
      return cameras.sees(cameras.current.$, position + d.vec3f(0, 1.1, 0), d.f32(2));
    })
    .$name('seen')
    .pipe(camera.inject());

  const sourceOf = (
    { label: kind, names, from, span }: Kind,
    name: string,
    start: number,
    cull: boolean,
    far = false,
  ): Source => {
    const label = `${kind} ${name}`;
    const listed = from.as('readonly');
    const base = modelOf(names[0]);
    const groups = names.length * (far ? 2 : 1);
    const group = tgpu
      .fn(
        [d.u32],
        d.u32,
      )((i) => {
        'use gpu';
        const row = listed.$[i];
        const diff = row.position - cameras.current.$.position;
        const coarse = far && std.dot(diff, diff) > AFAR2;
        return row.model - base + std.select(d.u32(0), names.length, coarse);
      })
      .pipe(camera.inject());
    const alive = (i: number) => {
      'use gpu';
      const row = listed.$[i];
      return row.model < NOTHING && (!cull || seen(row.position));
    };
    const listedRows = lists.create(
      root,
      { capacity: from.dataType.elementCount, span, alive },
      { draws: draws.slice(start, start + groups), group, label },
    );
    return {
      label,
      lists: listedRows,
      from,
      start,
      draw(pass) {
        for (const each of listedRows.groups) each.draw(pass);
      },
    };
  };

  let size = 0;
  let driving = 0;
  const standing: Kind = {
    label: 'standing',
    names: STANDING,
    from: laying.buffer,
    span: () => size * size * PER_CELL,
  };
  const cars: Kind = { label: 'cars', names: CARS, from: carRows, span: () => driving };
  const shown = {
    standing: sourceOf(standing, 'shown', FIRST_DRAWS.things, true, true),
    cars: sourceOf(cars, 'shown', FIRST_DRAWS.cars, true, true),
  };
  const casting = sourceOf(standing, 'casting', FIRST_DRAWS.things + STANDING.length, false);
  const ground = createGround(root, {
    pool,
    looks,
    draws,
    grid,
    aim,
    display,
    relief,
    seen,
    cells: () => size * size,
  });
  const culled = [...ground.culled, shown.standing.lists, shown.cars.lists];
  const settled = [...ground.settled, casting.lists];

  const solidsOf = (source: Source) => {
    const listed = source.from.as('readonly');
    return passes
      .drawing({
        label: source.label,
        primitive: { cullMode: 'back' },
        Vertex: Corner,
        at: (vertexIndex, instanceIndex) => {
          'use gpu';
          const slot = source.lists.slot(looks.$[vertexIndex].y - source.start, instanceIndex);
          const row = listed.$[slot];
          const v = meshPool.vertexAt(vertexIndex);
          const fwd = row.forward;
          const right = std.normalize(d.vec3f(fwd.z, 0, -fwd.x));
          const up = std.cross(fwd, right);
          const p = v.position * d.vec3f(row.across, row.up, row.across);
          const world = right * p.x + up * p.y + fwd * p.z + row.position - row.moved * ago.$;
          let shines = d.u32(SHINES.nothing);
          if (row.model >= FIRST_CAR) shines = SHINES.headlights;
          else if (row.model === model('lamp')) shines = SHINES.lamp;
          else if (isBuilding(row.model)) shines = SHINES.windows;
          const face = std.dot(std.round(v.normal.xz), d.vec2f(3, 1));
          return Corner({
            position: cameras.toClip(world),
            world,
            normal: right * v.normal.x + up * v.normal.y + fwd * v.normal.z,
            color: paintedWith(looks.$[vertexIndex].x, row.tint),
            at: v.position,
            facing: v.normal,
            shines,
            seed: std.fract(d.f32(slot % 4096) * 0.618034) * 97 + face,
          });
        },
        pixelOf: (c) => {
          'use gpu';
          const light = lit(
            c.color.xyz,
            c.color.w,
            c.world,
            std.normalize(c.normal),
            std.exp(c.at.y * -2),
          );
          let shine = d.vec3f();
          if (dusk.$ > 0) {
            const wall = std.select(c.at.x, c.at.z, std.abs(c.facing.x) > std.abs(c.facing.z));
            const panes = d.vec2f(wall, c.at.y - 0.3) * 7;
            const soft = std.max(std.fwidth(panes), d.vec2f(1e-4));
            const inside = std.saturate(
              (d.vec2f(0.28, 0.3) - std.abs(std.fract(panes) - 0.5)) / soft + 0.5,
            );
            if (c.shines === SHINES.windows && std.abs(c.facing.y) < 0.3) {
              randf.seed3(d.vec3f(std.floor(panes), c.seed));
              const awake = d.f32(randf.sample() < 0.55);
              const tone = std.mix(WARM, PALE, randf.sample() ** 4) * (0.6 + randf.sample());
              if (c.color.z > c.color.x * 1.9) shine = tone * (0.12 + awake * 0.5);
              else if (c.color.x < 0.1 && c.at.y < 0.3 && c.color.z < c.color.x * 1.6)
                shine = WARM * 0.75;
              else if (c.color.x > 0.45 && c.at.y > 0.08)
                shine = tone * (inside.x * inside.y * awake * 1.5);
            } else if (
              c.shines === SHINES.headlights &&
              std.abs(c.at.y - 0.06) < 0.025 &&
              std.abs(c.facing.z) > 0.6
            ) {
              shine = std.select(d.vec3f(2.2, 0.132, 0.066), PALE * 3, c.facing.z > 0);
            } else if (c.shines === SHINES.lamp && c.at.y > 0.55 && c.at.z < -0.05) {
              shine = WARM * 6;
            }
          }
          return d.vec4f(light * shade.$ + shine * dusk.$, 1);
        },
        indices: pool.indices,
        draw: source.draw,
      })
      .pipe(drawnFrom(pool));
  };

  return {
    tiles: ground.tiles,
    decks: ground.decks,
    solids: [solidsOf(shown.standing), solidsOf(shown.cars)],
    casters: { tiles: ground.casters, standing: solidsOf(casting) },
    glow,
    cards,

    initAsync: () => pipelines.compile([laying, traffic, glow, ...culled, ...settled]),

    lay(pass: TgpuComputePass, across: number) {
      size = across;
      laying.step(pass);
      for (const list of settled) list.compact(pass);
    },

    drive(pass: TgpuComputePass, dt: number, count: number) {
      driving = count;
      traffic.step(pass, dt, count);
    },

    cull(pass: TgpuComputePass) {
      for (const list of culled) list.compact(pass);
    },

    reset() {
      laying.reset();
      cards.reset();
    },

    destroy() {
      const made = [pool, laying, carRows, traffic, glow, cards, ...culled, ...settled];
      for (const each of made) each.destroy();
      looks.buffer.destroy();
    },
  };
}
