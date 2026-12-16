// Draws what stands on the map. The GPU lists every piece by its model, each one indirect draw
// however the map turns out, and those far from the eye by a coarser one

import {
  cameras,
  history,
  liveLists,
  meshPool,
  passes,
  pipelines,
  type CameraBase,
} from '@typegpu/kit';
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
import { AFAR, seenFromAfar } from './afar.ts';
import { createCards } from './cards.ts';
import { createGlow } from './glow.ts';
import { CELLS, STEPS, type Grid } from './grid.ts';
import type { Ground } from './land.ts';
import { createLaying, isBuilding, PER_CELL } from './lay.ts';
import { countIn, optionOf } from './options.ts';
import { paintsOf } from './paint.ts';
import { deckLit, paintedWith, pieceLit, SHINES, tileLit, UNDERSIDE } from './palette.ts';
import { modelOf, NOTHING, Piece, SLAB, THIN, turned } from './piece.ts';
import type { Relief } from './relief.ts';
import type { Roads } from './roads.ts';
import { GROUND, type Rules } from './rules.ts';
import { CARD, type Display } from './shown.ts';
import { CARS, GROUNDS, PAVED, STANDING, type ModelName } from './tiles.ts';
import { createTraffic, MOST_CARS } from './traffic.ts';

const GRASS = modelOf('terrain-grass');
const PAVEMENT = modelOf(PAVED['terrain-grass']);
const LAMP = modelOf('lamp');
const FIRST_CAR = modelOf(CARS[0]);

/** How wide a card is that isn't part of the ground yet. */
const CUT = 0.93;
/** How far a deck reaches into the ground, so that none hangs over a slope. */
const ROOT = 0.2;
/**
 * How deep the earth lies under a deck, which shows in the gap between two: over the water that
 * reaches under the land by a lake. Its patches along each side keep it under uneven ground.
 */
const BED = 0.05;
const PATCHES = 3;
/** The share of the top card's width those under it have, so that no two walls lie in one plane. */
const INSET = 0.988;

/** From 0 for a tile in the ground to 1 for a card, on a deck `level` high or `tipped` over. */
const looseAt = (level: number, tipped: number) => {
  'use gpu';
  return std.saturate(std.max(level * 20, tipped * 4));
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

/** 0, or 1 where a pass asks where a piece was last frame. */
const ago = tgpu.accessor(d.f32);

const tilted = (v: d.v3f, pitch: number) => {
  'use gpu';
  const c = std.cos(pitch);
  const s = std.sin(pitch);
  return d.vec3f(v.x, v.y * c + v.z * s, v.z * c - v.y * s);
};

const QUAD = [
  [-1, -1],
  [1, -1],
  [1, 1],
  [-1, 1],
] as const;
/** A box a tile across with no bottom, from 0 to 1, and the bed it stands in at -1. */
const BOX = (() => {
  const faces = [
    { normal: [0, 1, 0], u: [0, 0, 1], v: [1, 0, 0] },
    { normal: [0, 0, -1], u: [0, 1, 0], v: [1, 0, 0] },
    { normal: [1, 0, 0], u: [0, 1, 0], v: [0, 0, 1] },
    { normal: [0, 0, 1], u: [0, 1, 0], v: [-1, 0, 0] },
    { normal: [-1, 0, 0], u: [0, 1, 0], v: [0, 0, -1] },
  ];
  const box = faces.flatMap(({ normal, u, v }) =>
    QUAD.map(([a, b]) => {
      const [x, y, z] = [0, 1, 2].map((axis) => (normal[axis] + u[axis] * a + v[axis] * b) / 2);
      return { normal, at: [x, y + 0.5, z] };
    }),
  );
  const along = (patch: number, side: number) => (patch + (side + 1) / 2) / PATCHES - 0.5;
  const bed = Array.from({ length: PATCHES * PATCHES }, (_, patch) =>
    QUAD.map(([a, b]) => ({
      normal: [0, 1, 0],
      at: [along(patch % PATCHES, b), -1, along(Math.floor(patch / PATCHES), a)],
    })),
  ).flat();
  const corners = [...box, ...bed];
  const quads = Array.from({ length: corners.length / 4 }, (_, quad) => quad * 4);
  return {
    positions: Float32Array.from(corners.flatMap(({ at }) => at)),
    normals: Float32Array.from(corners.flatMap(({ normal }) => normal)),
    uvs: new Float32Array(corners.length * 2),
    indices: Uint32Array.from(
      quads.flatMap((first) => [0, 1, 2, 0, 2, 3].map((corner) => first + corner)),
    ),
  };
})();

type Row = d.Infer<typeof Piece>;

/** Whether a row may cast a shadow on others. Flat ground can't. */
const casts = (row: Row) => {
  'use gpu';
  const flat = row.model === GRASS || row.model === PAVEMENT;
  return !flat || row.size > 0.15 || row.up > 0.02 || row.pitch !== 0;
};

/** `capacity` rows of `from`, from `first` on, each with one of the models `names`. */
interface Kind {
  readonly label: string;
  readonly names: readonly ModelName[];
  readonly from: TgpuBuffer<d.WgslArray<typeof Piece>> & StorageFlag;
  readonly first: number;
  readonly capacity: number;
  /** How many of them there are now. */
  readonly span: () => number;
}

/** Which rows of a kind to list, and what to draw them with. */
interface Listing {
  readonly name: string;
  /** The draw of the kind's first model. */
  readonly draw: number;
  /** Whether as many draws follow, of how the models look from afar. */
  readonly far?: boolean;
  readonly alive: (row: Row) => boolean;
}

/** The rows that a drawing draws. */
interface Source {
  readonly label: string;
  readonly lists: liveLists.LiveLists;
  readonly slotOf: (vertexIndex: number, instanceIndex: number) => number;
  readonly rowOf: (slot: number) => Row;
  readonly draw: (pass: TgpuRenderCommands) => void;
}

export interface PiecesOptions {
  readonly models: Readonly<Record<ModelName, Pick<Model, 'meshes'>>>;
  readonly grid: Grid;
  readonly rules: Rules;
  readonly roads: Roads;
  readonly land: Ground;
  readonly display: Display;
  readonly relief: Relief;
  readonly camera: CameraBase & cameras.CpuView;
}

export function createPieces(root: TgpuRoot, options: PiecesOptions) {
  const { models, grid, rules, roads, land, display, relief, camera } = options;
  /** Meshes by their number in the pool, which each of their vertices knows as well. */
  const looksOf = (names: readonly ModelName[]) =>
    names.map((name) => {
      const mesh = models[name].meshes[0];
      return { ...mesh, extra: { paint: paintsOf(mesh, name) } };
    });
  const tiles = looksOf(GROUNDS);
  const things = looksOf(STANDING);
  const vehicles = looksOf(CARS);
  const { material } = tiles[0];
  const looks = [
    ...tiles,
    ...things,
    // The post of a lamp is thinner than the detail that goes
    ...things.map((mesh, i) => (STANDING[i] === 'lamp' ? mesh : seenFromAfar(mesh))),
    ...vehicles,
    ...vehicles.map(seenFromAfar),
    { ...BOX, material },
  ];
  /** The draw of the first thing that stands on the ground, and of the first car. */
  const firsts = { things: tiles.length, cars: tiles.length + 2 * things.length };
  const pool = meshPool.create(root, {
    ...meshPool.roomFor(looks),
    extra: { draw: d.u32, paint: d.u32 },
  });
  const { meshes: draws } = pool.add({
    images: [],
    meshes: looks.map((mesh, draw) => ({
      ...mesh,
      extra: { ...mesh.extra, draw: new Uint32Array(mesh.positions.length / 3).fill(draw) },
    })),
  });

  const laying = createLaying(root, { models, grid, rules, land, display, relief });
  const laid = laying.buffer.as('readonly');
  const carRows = root
    .createBuffer(d.arrayOf(Piece, MOST_CARS))
    .$usage('storage')
    .$name('car pieces');
  const traffic = createTraffic(root, {
    grid,
    display,
    relief,
    roads,
    rows: carRows,
    model: FIRST_CAR,
    kinds: CARS.length,
  });
  const glow = createGlow(root, { grid, display, cars: carRows });
  const cards = createCards(root, { rules, camera, pool, meshOf: (tile) => draws[modelOf(tile)] });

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
  const sourceOf = (
    { label: kind, names, from, first, capacity, span }: Kind,
    { name, draw: start, far = false, alive }: Listing,
  ): Source => {
    const label = `${kind} ${name}`;
    const listed = from.as('readonly');
    const model = modelOf(names[0]);
    const groups = names.length * (far ? 2 : 1);
    const rowOf = (slot: number) => {
      'use gpu';
      return Piece(listed.$[first + slot]);
    };
    const lists = liveLists.create(root, {
      capacity,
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
  const cells: Kind = {
    label: 'ground',
    names: GROUNDS,
    from: laying.buffer,
    first: 0,
    capacity: CELLS,
    span: () => size * size,
  };
  const standing: Kind = {
    label: 'standing',
    names: STANDING,
    from: laying.buffer,
    first: CELLS,
    capacity: CELLS * PER_CELL,
    span: () => size * size * PER_CELL,
  };
  const cars: Kind = {
    label: 'cars',
    names: CARS,
    from: carRows,
    first: 0,
    capacity: MOST_CARS,
    span: () => driving,
  };
  const visible = {
    name: 'shown',
    alive: (row: Row) => {
      'use gpu';
      return seen(row.position);
    },
  };
  const shown = {
    ground: sourceOf(cells, { ...visible, draw: 0 }),
    standing: sourceOf(standing, { ...visible, draw: firsts.things, far: true }),
    cars: sourceOf(cars, { ...visible, draw: firsts.cars, far: true }),
  };
  // A shadow is coarser than what casts it
  const casting = {
    ground: sourceOf(cells, { name: 'casting', draw: 0, alive: casts }),
    standing: sourceOf(standing, {
      name: 'casting',
      draw: firsts.things + things.length,
      alive: casts,
    }),
  };
  const raised = liveLists.create(root, {
    capacity: CELLS,
    draws: [draws[looks.length - 1]],
    span: () => size * size,
    alive: (i) => {
      'use gpu';
      const row = laid.$[i];
      return row.up > 0 || row.pitch !== 0;
    },
    label: 'decks',
  });
  const culled = Object.values(shown).map(({ lists }) => lists);
  const settled = [...Object.values(casting).map(({ lists }) => lists), raised];

  const drawn = {
    color: passes.shaded,
    primitive: { cullMode: 'back' },
    inject: () => (cfg) => pool.inject()(cfg).with(ago, history.temporal(0, 1)),
    indices: pool.indices,
  } satisfies Partial<passes.Drawing<typeof Corner>>;

  /** Tiles bend to the ground. On a deck they are cards, which turn over towards a side. */
  const tilesOf = (source: Source): passes.Drawing<typeof TileCorner, d.Infer<typeof Seen>> => ({
    ...drawn,
    label: source.label,
    Vertex: TileCorner,
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      const slot = source.slotOf(vertexIndex, instanceIndex);
      const row = source.rowOf(slot);
      const vertex = meshPool.vertexAt(vertexIndex);
      const local = turned(vertex.position, row.yaw);
      const cell = d.vec2i(std.floor(grid.cellsAt(row.position.xz)));
      const share = std.saturate(local.xz + 0.5);
      const surface = relief.surfaceIn(cell, share);
      const middle = relief.surfaceIn(cell, d.vec2f(0.5));
      const slope = relief.leanIn(cell, share);

      const angle = std.mix(row.pitch, row.moved.x, ago.$);
      const c = std.cos(angle);
      const s = std.sin(angle);
      const tipped = std.abs(s);
      const away = d.vec2f(STEPS.$[d.u32(row.moved.y) & 3]);
      const level = std.mix(row.up, row.across, ago.$);
      const loose = looseAt(level, tipped);
      const flat = local.xz * std.mix(d.f32(1), CUT, loose);
      const along = std.dot(flat, away);
      // A card is thinner than the tile it turns into
      const over = std.max(vertex.position.y, THIN * loose) - GROUND;
      const aside = flat - away * along;
      const placed = aside + away * (along * c - over * s);
      // A lake's bed stays under it
      const dry = 1 - std.saturate((middle.w - middle.x) * 12);
      const base = std.mix(
        std.mix(surface.x, surface.y, ago.$),
        std.mix(middle.x, middle.y, ago.$),
        tipped,
      );
      const world = d.vec3f(
        row.position.x + placed.x,
        base + level * dry + along * s + over * c + tipped * 0.5,
        row.position.z + placed.y,
      );
      const n = turned(vertex.normal, row.yaw);
      const leant = d.vec3f(n.x - slope.x * n.y * c, n.y, n.z - slope.y * n.y * c);
      const toward = std.dot(leant.xz, away);
      const across = leant.xz - away * toward;
      const normal = across + away * (toward * c - leant.y * s);
      return TileCorner({
        position: cameras.toClip(world),
        world,
        normal: d.vec3f(normal.x, toward * s + leant.y * c, normal.y),
        crop: row.tint,
        state: d.vec3f(1 - row.grown, surface.z, surface.x - surface.w),
        paint: std.select(pool.extra.paint(vertexIndex), UNDERSIDE, vertex.normal.y < -0.5),
        share: d.vec3f(share, std.normalize(leant).y),
      });
    },
    pixelOf: (corner) => {
      'use gpu';
      const light = tileLit(
        corner.world,
        corner.normal,
        corner.paint,
        corner.state.x,
        corner.state.y,
        corner.state.z,
        corner.crop,
        corner.share.xy,
        corner.share.z,
      );
      // Yours has a rim of its own
      const frame = land.frameAt(corner.world.xz) * std.saturate(2 - corner.state.x);
      const ring = std.max(land.ringAt(corner.world.xz), frame);
      return Seen({ color: d.vec4f(std.mix(light, d.vec3f(1.6), ring), 1) });
    },
    draw: source.draw,
  });

  /** What the card `nth` from the bottom of a deck shows: 0 for open ground, 1 a road, 2 a river. */
  const kindOfCard = (left: d.v2u, nth: number) => {
    'use gpu';
    const road = roads.$[optionOf(left, std.min(nth, countIn(left) - 1))];
    if (road.rivers !== 0) return d.u32(2);
    return std.select(d.u32(0), 1, road.sides !== 0);
  };

  /** The cards under the top one, as one box a cell. */
  const decks: passes.Drawing<typeof DeckCorner, d.Infer<typeof Seen>> = {
    ...drawn,
    label: 'decks',
    Vertex: DeckCorner,
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      const slot = raised.slot(d.u32(0), instanceIndex);
      const row = laid.$[slot];
      const vertex = meshPool.vertexAt(vertexIndex);
      const level = std.mix(row.up, row.across, ago.$);
      const tipped = std.abs(std.sin(std.mix(row.pitch, row.moved.x, ago.$)));
      const cut = std.mix(d.f32(1), CUT, looseAt(level, tipped)) * INSET;
      // The bed is as wide as the cell, so that the beds of two decks meet
      const bed = vertex.position.y < -0.5;
      const local = vertex.position.xz * std.select(cut, 1, bed);
      const cell = grid.cellAt(slot);
      // Bent to the ground as the tile on top is
      const surface = relief.surfaceIn(cell, vertex.position.xz + 0.5);
      const middle = relief.surfaceIn(cell, d.vec2f(0.5));
      const dry = 1 - std.saturate((middle.w - middle.x) * 12);
      const top = level * dry - SLAB;
      const rise = std.select(std.mix(d.f32(-ROOT), top, vertex.position.y), -BED, bed);
      const ground = std.mix(surface.x, surface.y, ago.$);
      const world = d.vec3f(row.position.x + local.x, ground + rise, row.position.z + local.y);
      return DeckCorner({
        position: cameras.toClip(world),
        world,
        normal: vertex.normal,
        rise,
        options: display.replay.optionsAt(slot),
      });
    },
    pixelOf: (corner) => {
      'use gpu';
      const light = deckLit(
        corner.world,
        corner.normal,
        corner.rise,
        kindOfCard(corner.options, d.u32(std.max(corner.rise, 0) / CARD)),
      );
      return Seen({ color: d.vec4f(light, 1) });
    },
    draw: (pass) => raised.draw(pass, 0),
  };

  const solidsOf = (source: Source): passes.Drawing<typeof Corner, d.Infer<typeof Seen>> => ({
    ...drawn,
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
    tiles: tilesOf(shown.ground),
    decks,
    solids: [solidsOf(shown.standing), solidsOf(shown.cars)],
    casters: { tiles: tilesOf(casting.ground), standing: solidsOf(casting.standing) },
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
