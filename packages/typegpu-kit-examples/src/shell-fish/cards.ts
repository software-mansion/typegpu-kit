// Everything that swims, grows or lies in the tank is a card: a grid of character cells standing in
// 3D, whose picture is drawn into a tile of an atlas and then read back as characters

import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { SAMPLES } from './glyphs.ts';

const Card = d.struct({
  /** The grid's centre in the tank, and half the creature's length. */
  origin: d.vec3f,
  size: d.f32,
  /** One cell to the right, and which way the creature heads: 0 right, π left, π/2 away. */
  right: d.vec3f,
  yaw: d.f32,
  /** One cell up, and how far its mouth is open, 0 to 1. */
  up: d.vec3f,
  gape: d.f32,
  /** The point its characters are drawn to while it is swallowed, and how far they have come. */
  mouth: d.vec3f,
  suck: d.f32,
  /** Columns and rows, and the tile's first column and row in the atlas. */
  grid: d.vec2u,
  tile: d.vec2u,
  /** Its first cell, and what it is of its kind, such as the species of a fish. */
  first: d.u32,
  kind: d.u32,
  /** Where it is in its stroke, in radians, and how wide it swings. */
  phase: d.f32,
  swing: d.f32,
  /** Shown from 0 to 1, and how far it is blown up. */
  shown: d.f32,
  puff: d.f32,
  /** A number of its own, and how bright its name is. */
  seed: d.f32,
  lit: d.f32,
  /** How much of its picture shows behind the characters, and how much of the far water's colour. */
  fill: d.f32,
  haze: d.f32,
  /**
   * Its name: the first letter in `names`; the letters, and 256 times the cells one is wide; and the
   * column and row it starts at.
   */
  name: d.vec4u,
});
/** A card as shaders read it. */
export type CardGpu = d.InferGPU<typeof Card>;
export type CardState = {
  -readonly [K in keyof d.Infer<typeof Card>]: d.Infer<typeof Card>[K];
};

/** Bits of a cell: its glyph and whether anything was drawn, and the colour of its ink. */
const Cell = d.struct({ glyph: d.u32, ink: d.u32 });
/** Set on a cell's glyph while its tile has something in it. */
export const FULL = 0x100;
/** Set where a cell holds part of a letter of its card's name. */
export const NAMED = 0x200;
/** Set where the letter takes two cells by two; from this bit on, which of them it is, x then y. */
export const LARGE = 0x400;
export const PART = 11;

/** The share of a card's columns that a creature's side takes up, seen flat on. */
const SIDE = 0.78;

/**
 * Lays a card's name of `count` letters across the middle, twice as large as the cells if the
 * creature is long enough, and hides it while the creature is turned too far for all of it to fit.
 * `flat` is 1 when it is seen flat on and 0 from the front.
 */
export function fitName({ name, grid }: CardState, count: number, flat: number) {
  const space = grid.x * SIDE;
  const large = count * 2 <= space && grid.y > 3 ? 2 : 1;
  name.y = (count * large <= space * flat * 1.12 ? count : 0) + large * 256;
  name.z = Math.max(0, Math.round((grid.x - count * large) / 2));
  name.w = Math.floor((grid.y - large + 1) / 2);
}

export type Family = 'fish' | 'turtle' | 'crab' | 'weed' | 'wall' | 'sand';

/** Size of a card's grid in cells. */
export interface Grid {
  readonly family: Family;
  readonly columns: number;
  readonly rows: number;
  /** Its name, as its file's. Default none. */
  readonly name?: string;
}

/** Columns of cells in the atlas. */
const ACROSS = 224;
/** Clear cells kept between tiles. */
const GAP = 1;

export type Cards = ReturnType<typeof createCards>;

/** Allocates the atlas, the cells and one card for each of `grids`. */
export function createCards(
  root: TgpuRoot,
  grids: readonly Grid[],
  glyphOf: (character: string) => number,
) {
  // Shelves, tallest first
  const tiles: [number, number][] = grids.map(() => [0, 0]);
  const order = grids.map((_, i) => i);
  order.sort((a, b) => grids[b]!.rows - grids[a]!.rows);
  let [x, y, shelf] = [0, 0, 0];
  for (const i of order) {
    const { columns, rows } = grids[i]!;
    if (x + columns > ACROSS) {
      y += shelf + GAP;
      x = 0;
      shelf = 0;
    }
    tiles[i] = [x, y];
    x += columns + GAP;
    shelf = Math.max(shelf, rows);
  }
  const down = y + shelf;

  let cells = 0;
  const letters: number[] = [0];
  const states: CardState[] = grids.map(({ columns, rows, name = '' }, i) => {
    const first = cells;
    cells += columns * rows;
    const start = letters.length;
    letters.push(...Array.from(name, glyphOf));
    const state: CardState = {
      origin: d.vec3f(),
      size: 1,
      right: d.vec3f(1, 0, 0),
      yaw: 0,
      up: d.vec3f(0, 1, 0),
      gape: 0,
      mouth: d.vec3f(),
      suck: 0,
      grid: d.vec2u(columns, rows),
      tile: d.vec2u(...tiles[i]!),
      first,
      kind: 0,
      phase: 0,
      swing: 0,
      shown: 0,
      puff: 0,
      seed: i * 0.618,
      lit: 1,
      fill: 0.3,
      haze: 1,
      name: d.vec4u(start, 0, 0, 0),
    };
    fitName(state, name.length, 1);
    return state;
  });
  const owners = new Uint32Array(cells);
  states.forEach(({ first, grid }, i) => owners.fill(i, first, first + grid.x * grid.y));

  const all = root.createReadonly(d.arrayOf(Card, grids.length), states);
  const names = root.createReadonly(d.arrayOf(d.u32, letters.length), letters);
  const owner = root.createReadonly(d.arrayOf(d.u32, cells), Array.from(owners));
  const buffer = root.createBuffer(d.arrayOf(Cell, cells)).$usage('storage');

  const atlas = root
    .createTexture({
      size: [ACROSS * SAMPLES.across, down * SAMPLES.down],
      format: 'rgba16float',
    })
    .$usage('sampled', 'render');

  /** Stands one of a card's tile corners on the atlas, with the point's cell on the card. */
  const tileVertex = tgpu.vertexFn({
    in: { corner: d.builtin.vertexIndex, card: d.builtin.instanceIndex },
    out: {
      position: d.builtin.position,
      at: d.vec2f,
      card: d.interpolate('flat', d.u32),
    },
  })(({ corner, card }) => {
    'use gpu';
    const self = all.$[card];
    const unit = d.vec2f(d.f32(corner & 1), d.f32(corner >>> 1));
    const grid = d.vec2f(self.grid);
    const place = (d.vec2f(self.tile) + unit * grid) / d.vec2f(ACROSS, down);
    const hidden = self.shown <= 0;
    return {
      position: d.vec4f(
        std.select(place * d.vec2f(2, -2) + d.vec2f(-1, 1), d.vec2f(-3), hidden),
        0,
        1,
      ),
      at: (unit - 0.5) * grid * d.vec2f(1, -1),
      card,
    };
  });

  return {
    count: cells,
    down,
    across: ACROSS,
    /** The cards. Change their fields, then call `flush`. */
    states,
    /** The first card of `family`, and how many follow it. */
    span(family: Family): readonly [number, number] {
      const first = grids.findIndex((grid) => grid.family === family);
      return [first, grids.filter((grid) => grid.family === family).length];
    },
    all,
    names,
    owner,
    cells: buffer,
    Cell,
    atlas,
    /** The atlas as a pass draws into it. */
    into: atlas.createView('render'),
    picture: atlas.createView(d.texture2d(d.f32)),
    tileVertex,
    flush() {
      all.write(states);
    },
  };
}
