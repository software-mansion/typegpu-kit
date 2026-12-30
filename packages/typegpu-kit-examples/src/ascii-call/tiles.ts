// What the GPU knows of each tile of the call, and where each cell of its glyphs is

import { d, std, type TgpuUniform } from 'typegpu';

/** A tile's corner radius, in points. */
export const RADIUS = 14;
/** Tiles there can be: six people and a shared screen. */
export const TILES = 7;
/** Cells in all tiles together. */
export const CELLS = 131072;
/** What a cell takes up: itself, and the quarters it splits into where the picture has detail. */
export const PARTS = 5;

export const Tile = d.struct({
  /** Left, top, width and height on the page, in pixels. */
  rect: d.vec4f,
  /** A cell's size in pixels, the glyphs' slide to the left in cells, and the tile's lift. */
  cell: d.vec2f,
  slide: d.f32,
  lift: d.f32,
  /** Columns, one of them half outside, rows, the first instance, and whether it is muted, with
   * bit 1 for whether it was before this line. */
  columns: d.u32,
  rows: d.u32,
  first: d.u32,
  muted: d.u32,
  /** Where the tile's picture starts in the stage, in texels. */
  stage: d.vec2f,
  /** Where words come from, in pixels from the tile's top left. */
  mouth: d.vec2f,
  /** The line being said and the one before it: the first character, and how many there are with
   * gaps, plus 65536 for each without, which follow. */
  line: d.vec2u,
  before: d.vec2u,
  /** Which candidates the line and the one before it are spelled with, a bit each. */
  own: d.vec2u,
  owned: d.vec2u,
  /** The glyph of whatever hangs in the air. */
  flake: d.u32,
  /** How far from the mouth the line has reached, how far out the body has formed, and the
   * seconds since it was blown away or -1, all distances in tile heights; and how loud it is. */
  reach: d.f32,
  formed: d.f32,
  blown: d.f32,
  loud: d.f32,
  /** How much of its width shows the picture the glyphs are matched to, and how much of that shows
   * through them as blocks, on a bad connection. */
  bare: d.f32,
  blocks: d.f32,
  /** Where the blast came from, on the page in pixels. */
  blast: d.vec2f,
  /** Slope of the tile, as depth per pixel across and down. */
  slope: d.vec2f,
  paper: d.vec4f,
  /** The highlight's colour, and how much of it shows. */
  ring: d.vec4f,
});
export const Tiles = d.arrayOf(Tile, TILES);
export type TileInput = d.InferInput<typeof Tile>;

/** What the matcher found for a cell. */
export const Cell = d.struct({
  glyph: d.u32,
  /** How bright it is, which sets the glyph's weight. */
  tone: d.f32,
  /** Its ink, packed with `pack4x8unorm`, and in w how far it is a part the body starts from. */
  ink: d.u32,
  /** How far its surface stands out of the tile, in tile heights. */
  height: d.f32,
});

/** The tile an instance belongs to. Tiles come in order, each a panel and then its cells. */
export const tileOf = (tiles: TgpuUniform<typeof Tiles>) => (instance: number) => {
  'use gpu';
  let found = d.u32(0);
  for (let i = d.u32(1); i < TILES; i++) {
    if (instance >= tiles.$[i].first) {
      found = i;
    }
  }
  return found;
};

/** The column a slot shows in, as glyphs slide left and come back in on the right. */
const columnOf = (slot: number, slide: number, columns: number) => {
  'use gpu';
  const passed = d.u32(slide) % columns;
  return (slot + columns - passed) % columns;
};

/** Where a cell or a quarter of one is. */
const Spot = d.struct({
  /** Its top left in its tile and its size, in cells. */
  corner: d.vec2f,
  size: d.f32,
  /** Its place in the sentence that runs through the tile. */
  letter: d.u32,
});

/** Finds instance `index` of a tile, counted from its first cell. */
export const spotOf = (tile: d.InferGPU<typeof Tile>, index: number) => {
  'use gpu';
  const part = index % PARTS;
  const cell = std.intdiv(index, PARTS);
  const row = std.intdiv(cell, tile.columns);
  const column = columnOf(cell % tile.columns, tile.slide, tile.columns);
  const slid = d.u32(tile.slide);
  let corner = d.vec2f(d.f32(column) - std.fract(tile.slide), d.f32(row));
  let size = d.f32(1);
  let letter = column + slid + row * (tile.columns + 7);
  if (part > 0) {
    const right = (part - 1) & 1;
    const down = (part - 1) >>> 1;
    corner += d.vec2f(d.f32(right), d.f32(down)) * 0.5;
    size = 0.5;
    letter = (column + slid) * 2 + right + (row * 2 + down) * (tile.columns * 2 + 7);
  }
  return Spot({ corner, size, letter });
};
