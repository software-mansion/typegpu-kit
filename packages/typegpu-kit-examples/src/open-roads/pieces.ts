// Draws what stands on the map. The GPU lists every piece by its model, each one indirect draw
// however the map turns out, and those far from the eye by a coarser one

import { cameras, liveLists, meshPool, passes, pipelines, type CameraBase } from '@typegpu/kit';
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
import { createCards } from './cards.ts';
import { createGlow } from './glow.ts';
import type { Grid } from './grid.ts';
import { createGround } from './ground.ts';
import type { Aim } from './aim.ts';
import type { Ground } from './land.ts';
import { createLaying, isBuilding, PER_CELL } from './lay.ts';
import { paintsOf } from './paint.ts';
import { paintedWith, pieceLit, SHINES } from './palette.ts';
import { ago, drawnFrom, modelOf, NOTHING, Piece, turned } from './piece.ts';
import type { Relief } from './relief.ts';
import type { Display } from './shown.ts';
import { CARS, GROUNDS, MESHES, STANDING, type ModelName } from './tiles.ts';
import { createTraffic, FIRST_CAR, MOST_CARS } from './traffic.ts';

const LAMP = modelOf('lamp');

/** How far from the eye the detail is about a pixel that `afar` meshes leave out. */
const AFAR = 60;
/** The draws of the first thing that stands on the ground and of the first car. */
const FIRST_DRAWS = { things: GROUNDS.length, cars: GROUNDS.length + 2 * STANDING.length };

const Corner = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  normal: d.vec3f,
  color: d.vec4f,
  /** The same on the model itself, which of `SHINES` it has, and its own number. */
  at: d.vec3f,
  facing: d.vec3f,
  shines: d.u32,
  seed: d.f32,
});
const Seen = d.struct({ color: d.vec4f });

/** A number of its own for each row, from 0 to 1. */
const slotSeed = (slot: number) => {
  'use gpu';
  return d.f32(slot % 4096) * 0.618034;
};

const tilted = (v: d.v3f, pitch: number) => {
  'use gpu';
  const c = std.cos(pitch);
  const s = std.sin(pitch);
  return d.vec3f(v.x, v.y * c + v.z * s, v.z * c - v.y * s);
};

type Row = d.Infer<typeof Piece>;

/** Rows of `from`, each with one of the models `names`, and how many of them there are now. */
interface Kind {
  readonly label: string;
  readonly names: readonly ModelName[];
  readonly from: TgpuBuffer<d.WgslArray<typeof Piece>> & StorageFlag;
  readonly span: () => number;
}

/** The rows that a drawing draws. */
interface Source {
  readonly label: string;
  readonly lists: liveLists.LiveLists;
  readonly slotOf: (vertexIndex: number, instanceIndex: number) => number;
  readonly rowOf: (slot: number) => Row;
  readonly draw: (pass: TgpuRenderCommands) => void;
}

const always = (_row: Row) => {
  'use gpu';
  return true;
};

export interface PiecesOptions {
  readonly models: Readonly<Record<(typeof MESHES)[number], Pick<Model, 'meshes'>>>;
  readonly grid: Grid;
  readonly land: Ground;
  readonly aim: Aim;
  readonly display: Display;
  readonly relief: Relief;
  readonly camera: CameraBase & cameras.CpuView;
}

export function createPieces(root: TgpuRoot, options: PiecesOptions) {
  const { models, grid, land, aim, display, relief, camera } = options;
  const looks = MESHES.map((name, draw) => {
    const mesh = models[name].meshes[0];
    const paint = paintsOf(mesh.extra!.color!);
    return { ...mesh, extra: { paint, draw: new Uint32Array(paint.length).fill(draw) } };
  });
  const pool = meshPool.create(root, {
    ...meshPool.roomFor(looks),
    extra: { draw: d.u32, paint: d.u32 },
  });
  const { meshes: draws } = pool.add({ images: [], meshes: looks });

  const laying = createLaying(root, grid, land, display, relief);
  const carRows = root
    .createBuffer(d.arrayOf(Piece, MOST_CARS))
    .$usage('storage')
    .$name('car pieces');
  const traffic = createTraffic(root, { grid, display, relief, rows: carRows });
  const glow = createGlow(root, { grid, display, cars: carRows });
  const cards = createCards(root, { camera, pool, meshOf: (tile) => draws[modelOf(tile)] });

  const seen = tgpu
    .fn(
      [d.vec3f],
      d.bool,
    )((position) => {
      'use gpu';
      // Room for the tallest tower
      return cameras.sees(cameras.current.$, position + d.vec3f(0, 1.1, 0), d.f32(2));
    })
    .$name('seen')
    .pipe(camera.inject());
  const isFar = tgpu
    .fn(
      [d.vec3f],
      d.bool,
    )((position) => {
      'use gpu';
      return std.distance(position, cameras.current.$.position) > AFAR;
    })
    .$name('is far')
    .pipe(camera.inject());
  /**
   * The rows of a kind that are `alive`, listed for the draws from `start` on and, where `far`, as
   * many more of how the models look from afar.
   */
  const sourceOf = (
    { label: kind, names, from, span }: Kind,
    name: string,
    start: number,
    alive: (row: Row) => boolean,
    far = false,
  ): Source => {
    const label = `${kind} ${name}`;
    const listed = from.as('readonly');
    const model = modelOf(names[0]);
    const groups = names.length * (far ? 2 : 1);
    const rowOf = (slot: number) => {
      'use gpu';
      return Piece(listed.$[slot]);
    };
    const lists = liveLists.create(root, {
      capacity: from.dataType.elementCount,
      draws: draws.slice(start, start + groups),
      span,
      group: (i) => {
        'use gpu';
        const row = rowOf(i);
        const coarse = far && isFar(row.position);
        return row.model - model + std.select(d.u32(0), names.length, coarse);
      },
      alive: (i) => {
        'use gpu';
        const row = rowOf(i);
        return row.model < NOTHING && alive(row);
      },
      label,
    });
    return {
      label,
      lists,
      rowOf,
      slotOf: (vertexIndex, instanceIndex) => {
        'use gpu';
        return lists.slot(pool.extra.draw(vertexIndex) - start, instanceIndex);
      },
      draw(pass) {
        for (let group = 0; group < groups; group++) lists.draw(pass, group);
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
  const visible = (row: Row) => {
    'use gpu';
    return seen(row.position);
  };
  const shown = {
    standing: sourceOf(standing, 'shown', FIRST_DRAWS.things, visible, true),
    cars: sourceOf(cars, 'shown', FIRST_DRAWS.cars, visible, true),
  };
  // A shadow is coarser than what casts it
  const casting = sourceOf(standing, 'casting', FIRST_DRAWS.things + STANDING.length, always);
  const ground = createGround(root, {
    pool,
    draws,
    grid,
    aim,
    display,
    relief,
    crops: laying.crops,
    seen,
    cells: () => size * size,
  });
  const culled = [...ground.culled, shown.standing.lists, shown.cars.lists];
  const settled = [...ground.settled, casting.lists];

  const solidsOf = (source: Source): passes.Drawing<typeof Corner, d.Infer<typeof Seen>> => ({
    ...drawnFrom(pool),
    label: source.label,
    Vertex: Corner,
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      const slot = source.slotOf(vertexIndex, instanceIndex);
      const row = source.rowOf(slot);
      const vertex = meshPool.vertexAt(vertexIndex);
      const scale = d.vec3f(row.across, row.up, row.across);
      const at = row.position - row.moved * ago.$;
      let shines = d.u32(SHINES.nothing);
      if (row.model >= FIRST_CAR) shines = SHINES.headlights;
      else if (row.model === LAMP) shines = SHINES.lamp;
      else if (isBuilding(row.model)) shines = SHINES.windows;
      const world = turned(tilted(vertex.position * scale, row.pitch), row.yaw) + at;
      return Corner({
        position: cameras.toClip(world),
        world,
        normal: turned(tilted(vertex.normal, row.pitch), row.yaw),
        color: paintedWith(pool.extra.paint(vertexIndex), row.tint),
        at: vertex.position,
        facing: vertex.normal,
        shines,
        seed: std.fract(slotSeed(slot)) * 97,
      });
    },
    pixelOf: (corner) => {
      'use gpu';
      const light = pieceLit(
        corner.world,
        corner.normal,
        corner.color,
        corner.at,
        corner.facing,
        corner.shines,
        corner.seed,
      );
      return Seen({ color: d.vec4f(light, 1) });
    },
    draw: source.draw,
  });

  return {
    tiles: ground.tiles,
    decks: ground.decks,
    solids: [solidsOf(shown.standing), solidsOf(shown.cars)],
    casters: { tiles: ground.casters, standing: solidsOf(casting) },
    glow,
    cards,

    initAsync: () => pipelines.compile([laying, traffic, glow, ...culled, ...settled]),

    /** Moves the pieces of a map `across` cells wide, and lists the decks and what casts shadows. */
    lay(pass: TgpuComputePass, across: number) {
      size = across;
      laying.step(pass);
      for (const lists of settled) lists.compact(pass);
    },

    /** Drives `count` cars on for a frame. */
    drive(pass: TgpuComputePass, dt: number, count: number) {
      driving = count;
      traffic.step(pass, dt, count);
    },

    /** Lists the pieces the camera sees. */
    cull(pass: TgpuComputePass) {
      for (const lists of culled) lists.compact(pass);
    },

    reset() {
      laying.reset();
      cards.reset();
    },

    destroy() {
      const made = [pool, laying, carRows, traffic, glow, cards, ...culled, ...settled];
      for (const each of made) each.destroy();
    },
  };
}
