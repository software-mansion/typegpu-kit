// Draws what stands on the map. The GPU lists every piece by its model, each one indirect draw
// however the map turns out, and those far from the eye by a coarser one

import { cameras, liveLists, meshPool, passes, pipelines, type CameraBase } from '@typegpu/kit';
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
import { createCards } from './cards.ts';
import { createGlow } from './glow.ts';
import type { Grid } from './grid.ts';
import { createGround } from './ground.ts';
import type { Aim } from './aim.ts';
import type { Ground } from './land.ts';
import { createLaying, isBuilding, PER_CELL } from './lay.ts';
import { paintsOf } from './paint.ts';
import { dusk, lit, paintedWith, shade } from './palette.ts';
import { ago, drawnFrom, model, modelOf, NOTHING, Piece } from './piece.ts';
import type { Relief } from './relief.ts';
import type { Display } from './shown.ts';
import { CARS, GROUNDS, MESHES, STANDING, type ModelName } from './tiles.ts';
import { createTraffic, FIRST_CAR, MOST_CARS } from './traffic.ts';

/** How far from the eye the detail is about a pixel that `afar` meshes leave out. */
const AFAR = 60;
/** The draws of the first thing that stands on the ground and of the first car. */
const FIRST_DRAWS = { things: GROUNDS.length, cars: GROUNDS.length + 2 * STANDING.length };

const Corner = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  normal: d.vec3f,
  color: d.vec4f,
  /** The same on the model itself, which of `SHINES` it has, and a number of its own for each face. */
  at: d.vec3f,
  facing: d.vec3f,
  shines: d.u32,
  seed: d.f32,
});
const Seen = d.struct({ color: d.vec4f });

/** What shines on a piece at night. */
const SHINES = { nothing: 0, windows: 1, headlights: 2, lamp: 3 };
const WARM = d.vec3f(1, 0.62, 0.26);
const PALE = d.vec3f(0.85, 0.92, 1);
const RED = d.vec3f(1, 0.06, 0.03);
/** The top of a ground floor, which has shop windows where its walls are dark. */
const SHOPFRONT = 0.3;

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
    const base = modelOf(names[0]);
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
        return row.model - base + std.select(d.u32(0), names.length, coarse);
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
      else if (row.model === model('lamp')) shines = SHINES.lamp;
      else if (isBuilding(row.model)) shines = SHINES.windows;
      const fwd = row.forward;
      const right = std.normalize(d.vec3f(fwd.z, 0, -fwd.x));
      const up = std.cross(fwd, right);
      const p = vertex.position * scale;
      const world = right * p.x + up * p.y + fwd * p.z + at;
      const face = std.dot(std.round(vertex.normal.xz), d.vec2f(3, 1));
      return Corner({
        position: cameras.toClip(world),
        world,
        normal: right * vertex.normal.x + up * vertex.normal.y + fwd * vertex.normal.z,
        color: paintedWith(pool.extra.paint(vertexIndex), row.tint),
        at: vertex.position,
        facing: vertex.normal,
        shines,
        seed: std.fract(d.f32(slot % 4096) * 0.618034) * 97 + face,
      });
    },
    pixelOf: (corner) => {
      'use gpu';
      const at = corner.at;
      const facing = corner.facing;
      const color = corner.color.xyz;
      // Windows, seven a tile along a wall and up it
      const panes =
        d.vec2f(std.select(at.x, at.z, std.abs(facing.x) > std.abs(facing.z)), at.y - SHOPFRONT) *
        7;
      const soft = std.max(std.fwidth(panes), d.vec2f(1e-4));
      const inside = std.saturate(
        (d.vec2f(0.28, 0.3) - std.abs(std.fract(panes) - 0.5)) / soft + 0.5,
      );
      const near = std.exp(at.y * -2);
      const light = lit(color, corner.color.w, corner.world, std.normalize(corner.normal), near);
      let shine = d.vec3f();
      if (corner.shines === SHINES.windows && dusk.$ > 0 && std.abs(facing.y) < 0.3) {
        randf.seed3(d.vec3f(std.floor(panes), corner.seed));
        const awake = std.select(d.f32(0), 1, randf.sample() < 0.55);
        const tone = std.mix(WARM, PALE, randf.sample() ** 4) * (0.6 + randf.sample());
        // Walls of glass are lit all over, dark ground floors are shops, and pale walls have windows
        if (color.z > color.x * 1.9) shine = tone * (0.12 + awake * 0.5);
        else if (color.x < 0.1 && at.y < SHOPFRONT && color.z < color.x * 1.6) shine = WARM * 0.75;
        else if (color.x > 0.45 && at.y > 0.08) shine = tone * (inside.x * inside.y * awake * 1.5);
      } else if (corner.shines === SHINES.headlights) {
        const band = std.abs(at.y - 0.06) < 0.025 && std.abs(facing.z) > 0.6;
        if (band) shine = std.select(RED * 2.2, PALE * 3, facing.z > 0);
      } else if (corner.shines === SHINES.lamp && at.y > 0.55 && at.z < -0.05) shine = WARM * 6;
      return Seen({ color: d.vec4f(light * shade.$ + shine * dusk.$, 1) });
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
