// The editor's typeface: every printable ASCII character as pen strokes in a cell, baked into an
// atlas of distances so it stays sharp at any size

import { images } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';

/** A cell's size in the units the strokes below are drawn in. */
export const CELL = { width: 10, height: 18 };
/** Half the pen's width at regular weight, in the same units. */
export const PEN = 0.66;
/** Columns and rows of points a cell is sampled at to compare shapes, in the city and here. */
export const SAMPLES = { x: 6, y: 10 };
/** Columns and rows of regions those points are averaged in. Fits four `vec4f`. */
export const REGIONS = { x: 3, y: 5 };

/**
 * One line a character: its strokes, parted by `;`. A stroke is the radius its corners are rounded
 * by, then its points, and `z` to close it. A `*` is a dot.
 */
const STROKES: Readonly<Record<string, string>> = {
  '!': '0 5,3.4 5,10.4;* 5,13.5',
  '"': '0 3.4,3.2 3.4,6.6;0 6.6,3.2 6.6,6.6',
  '#': '0 4.1,4 3.1,14;0 7.1,4 6.1,14;0 1.4,7.4 8.8,7.4;0 1,10.8 8.4,10.8',
  $: '2.3 7.8,4.6 2.2,4.6 2.2,8.8 7.8,8.8 7.8,13 2.2,13;0 5,2.6 5,15.2',
  '%': '1.4 1.2,3.6 4.2,3.6 4.2,7.4 1.2,7.4 z;1.4 5.8,10.2 8.8,10.2 8.8,14 5.8,14 z;0 8,3.8 2,13.8',
  '&': '1.8 6.8,5.4 6.8,3.4 2.8,3.4 2.8,7.2 8.4,14;2.4 4,8.6 1.7,8.6 1.7,14 7.8,14 7.8,10',
  "'": '0 5,3.2 5,6.8',
  '(': '2.6 7,2.2 3.6,5.2 3.6,12.8 7,15.8',
  ')': '2.6 3,2.2 6.4,5.2 6.4,12.8 3,15.8',
  '*': '0 5,5.4 5,11.8;0 2.2,7 7.8,10.2;0 2.2,10.2 7.8,7',
  '+': '0 5,6 5,12.6;0 1.7,9.3 8.3,9.3',
  ',': '* 5,13.5;0 5.3,13.6 3.9,16.6',
  '-': '0 2,9.3 8,9.3',
  '.': '* 5,13.5',
  '/': '0 8.1,2.6 1.9,15.4',
  '0': '3 2,3.4 8,3.4 8,14 2,14 z;0 4.3,10.4 5.7,7',
  '1': '0 2.3,5.6 5.2,3.4 5.2,14;0 2.3,14 8.1,14',
  '2': '2.7 2.1,6 2.1,3.4 7.9,3.4 7.9,8.2 2.1,14;0 2.1,14 8.1,14',
  '3': '2.4 2,3.4 7.8,3.4 7.8,8.5 4,8.5;2.7 4,8.5 8.1,8.5 8.1,14 2,14',
  '4': '0 6.7,14 6.7,3.4 1.6,11 8.7,11',
  '5': '0 7.7,3.4 2.5,3.4 2.3,8;2.9 2.3,7.8 8.1,7.8 8.1,14 2,14',
  '6': '3 7.5,3.4 2,3.4 2,14 8,14 8,8.2 2,8.2',
  '7': '0 1.9,3.4 8.1,3.4 4,14',
  '8': '2.4 2.4,3.4 7.6,3.4 7.6,8.4 2.4,8.4 z;2.6 2,8.4 8,8.4 8,14 2,14 z',
  '9': '3 2.5,14 8,14 8,3.4 2,3.4 2,9.4 8,9.4',
  ':': '* 5,7.7;* 5,13.5',
  ';': '* 5,7.7;* 5,13.5;0 5.3,13.6 3.9,16.6',
  '<': '0 7.8,5 2,9.2 7.8,13.4',
  '=': '0 1.8,7.5 8.2,7.5;0 1.8,11.1 8.2,11.1',
  '>': '0 2.2,5 8,9.2 2.2,13.4',
  '?': '2.5 2.3,5.6 2.3,3.4 7.8,3.4 7.8,8 5,8 5,10.6;* 5,13.5',
  '@': '3 7.6,16 1.3,16 1.3,4.4 8.8,4.4 8.8,12.7 6.5,12.7;1.4 6.5,8 3.9,8 3.9,12.7 6.5,12.7 z',
  A: '0 1.5,14 5,3.4 8.5,14;0 2.8,10.4 7.2,10.4',
  B: '0 2,3.4 2,14;2.4 2,3.4 7.6,3.4 7.6,8.4 2,8.4;2.7 2,8.4 8.1,8.4 8.1,14 2,14',
  C: '3.2 8.1,3.4 1.9,3.4 1.9,14 8.1,14',
  D: '0 2,3.4 2,14;3.6 2,3.4 8.1,3.4 8.1,14 2,14',
  E: '0 7.9,3.4 2.2,3.4 2.2,14 7.9,14;0 2.2,8.5 7.3,8.5',
  F: '0 8,3.4 2.3,3.4 2.3,14;0 2.3,8.8 7.4,8.8',
  G: '3.2 8,3.4 1.9,3.4 1.9,14 8.1,14;0 8.1,14 8.1,9 5.2,9',
  H: '0 2,3.4 2,14;0 8,3.4 8,14;0 2,8.6 8,8.6',
  I: '0 2.3,3.4 7.7,3.4;0 5,3.4 5,14;0 2.3,14 7.7,14',
  J: '0 3.8,3.4 7.4,3.4;3 7.4,3.4 7.4,14 1.9,14 1.9,11',
  K: '0 2,3.4 2,14;0 8,3.4 2,9.7;0 4.1,7.5 8.3,14',
  L: '0 2.4,3.4 2.4,14 8.1,14',
  M: '0 1.5,14 1.5,3.4 5,9.2 8.5,3.4 8.5,14',
  N: '0 2,14 2,3.4 8,14 8,3.4',
  O: '3.2 1.9,3.4 8.1,3.4 8.1,14 1.9,14 z',
  P: '0 2,3.4 2,14;2.8 2,3.4 8.1,3.4 8.1,9.4 2,9.4',
  Q: '3.2 1.9,3.4 8.1,3.4 8.1,14 1.9,14 z;0 5.3,11.2 8.4,16',
  R: '0 2,3.4 2,14;2.8 2,3.4 8,3.4 8,9.2 2,9.2;0 5,9.2 8.3,14',
  S: '2.6 7.9,3.4 2,3.4 2,8.6 8,8.6 8,14 2,14',
  T: '0 1.5,3.4 8.5,3.4;0 5,3.4 5,14',
  U: '3 2,3.4 2,14 8,14 8,3.4',
  V: '0 1.6,3.4 5,14 8.4,3.4',
  W: '0 1.1,3.4 2.9,14 5,7 7.1,14 8.9,3.4',
  X: '0 1.8,3.4 8.2,14;0 8.2,3.4 1.8,14',
  Y: '0 1.6,3.4 5,9 8.4,3.4;0 5,9 5,14',
  Z: '0 2,3.4 8,3.4 2,14 8.1,14',
  '[': '0 7,2.4 3.8,2.4 3.8,15.6 7,15.6',
  '\\': '0 1.9,2.6 8.1,15.4',
  ']': '0 3,2.4 6.2,2.4 6.2,15.6 3,15.6',
  '^': '0 2.2,7.4 5,3.6 7.8,7.4',
  _: '0 1,16.2 9,16.2',
  '`': '0 4,3 6,5.8',
  a: '2.5 2.4,7 7.8,7 7.8,14;1.8 7.8,10.2 2,10.2 2,14 7.8,14',
  b: '0 2.1,3 2.1,14;2.7 2.1,7 8,7 8,14 2.1,14',
  c: '2.9 8,7 2,7 2,14 8,14',
  d: '0 7.9,3 7.9,14;2.7 7.9,7 2,7 2,14 7.9,14',
  e: '0 2,10.5 8,10.5;2.8 8,10.5 8,7 2,7 2,14 7.7,14',
  f: '2.4 8.2,3.2 4.6,3.2 4.6,14;0 2,7.4 7.9,7.4',
  g: '2.7 7.9,7 2,7 2,13.6 7.9,13.6;2.5 7.9,7 7.9,17 2.6,17',
  h: '0 2.1,3 2.1,14;2.8 2.1,7 7.9,7 7.9,14',
  i: '0 2.7,7 5.2,7 5.2,14;0 2.2,14 8.2,14;* 5,3.8',
  j: '0 3,7 6.5,7;2.5 6.5,7 6.5,17 2.4,17;* 6.3,3.8',
  k: '0 2.3,3 2.3,14;0 7.8,7 2.3,11.2;0 4.3,9.7 8.1,14',
  l: '0 2.5,3.2 5,3.2;2.2 5,3.2 5,14 8.2,14',
  m: '0 1.3,7 1.3,14;1.7 1.3,7 5,7 5,14;1.7 5,7 8.7,7 8.7,14',
  n: '0 2.1,7 2.1,14;2.8 2.1,7 7.9,7 7.9,14',
  o: '2.9 2,7 8,7 8,14 2,14 z',
  p: '0 2.1,7 2.1,17.2;2.7 2.1,7 8,7 8,14 2.1,14',
  q: '0 7.9,7 7.9,17.2;2.7 7.9,7 2,7 2,14 7.9,14',
  r: '0 2.9,7 2.9,14;2.9 2.9,10.6 2.9,7 8,7',
  s: '1.75 7.7,7 2.1,7 2.1,10.5 7.9,10.5 7.9,14 2.1,14',
  t: '2.4 4.6,3.8 4.6,14 8.1,14;0 1.9,7.2 8,7.2',
  u: '2.8 2.1,7 2.1,14 7.9,14;0 7.9,7 7.9,14',
  v: '0 1.8,7 5,14 8.2,7',
  w: '0 1.1,7 3.1,14 5,8.4 6.9,14 8.9,7',
  x: '0 2,7 8,14;0 8,7 2,14',
  y: '0 1.8,7 5.1,13.8;0 8.2,7 5.1,14.4 3.4,17 2.2,17',
  z: '0 2.2,7 7.8,7 2.2,14 8,14',
  '{': '1.6 7.4,2.4 4.8,2.4 4.8,9 2.4,9;1.6 2.4,9 4.8,9 4.8,15.6 7.4,15.6',
  '|': '0 5,1.8 5,16.4',
  '}': '1.6 2.6,2.4 5.2,2.4 5.2,9 7.6,9;1.6 7.6,9 5.2,9 5.2,15.6 2.6,15.6',
  '~': '1.6 1.5,10.4 1.5,8.2 5,8.2 5,10.4 8.5,10.4 8.5,8.2',
};

/** The first character of the face, a space, and how many follow it. */
const FIRST = 32;
export const GLYPHS = 95;
/** The number a shader knows a character by. Anything outside the face is a space. */
export const glyphOf = (character: string) => {
  const glyph = character.charCodeAt(0) - FIRST;
  return glyph > 0 && glyph < GLYPHS ? glyph : 0;
};

type Point = readonly [number, number];
/** A straight piece of a stroke: both ends, and how much fatter than the pen it is. */
type Segment = readonly [number, number, number, number, number];

/** Straight pieces a rounded corner is drawn in. */
const BENDS = 6;
/** How much wider than the pen a dot is. */
const DOT = 0.42;

function strokeOf(spec: string, bends = BENDS): Segment[] {
  const words = spec.split(' ');
  const [first, ...rest] = words;
  const points = rest
    .filter((word) => word !== 'z')
    .map((word) => word.split(',').map(Number) as unknown as Point);
  if (first === '*') return points.map(([x, y]) => [x, y, x, y, DOT]);

  const radius = Number(first);
  const closed = rest.at(-1) === 'z';
  const path: Point[] = [];
  for (const [i, corner] of points.entries()) {
    const before = points[i - 1] ?? (closed ? points.at(-1) : undefined);
    const after = points[i + 1] ?? (closed ? points[0] : undefined);
    if (!before || !after || radius === 0) {
      path.push(corner);
      continue;
    }
    const towards = (to: Point): Point => {
      const [dx, dy] = [to[0] - corner[0], to[1] - corner[1]];
      const share = Math.min(0.5, radius / Math.hypot(dx, dy));
      return [corner[0] + dx * share, corner[1] + dy * share];
    };
    const [from, to] = [towards(before), towards(after)];
    for (let k = 0; k <= bends; k++) {
      const t = k / bends;
      // Between a quadratic curve and a circle's arc, with the squareness of a screen face
      const [a, b, c] = [(1 - t) ** 2, 2 * t * (1 - t), t ** 2];
      path.push([from[0] * a + corner[0] * b + to[0] * c, from[1] * a + corner[1] * b + to[1] * c]);
    }
  }
  if (closed) path.push(path[0]!);
  return path.slice(1).map((to, i) => [...path[i]!, ...to, 0]);
}

const piecesOf = (character: string, bends?: number) =>
  (STROKES[character] ?? '')
    .split(';')
    .filter((spec) => spec !== '')
    .flatMap((spec) => strokeOf(spec, bends));

const PIECES = Array.from({ length: GLYPHS }, (_, glyph) =>
  piecesOf(String.fromCharCode(glyph + FIRST)),
);

/** A character as a few straight rods. */
export const rodsOf = (character: string) => piecesOf(character, 3);

/** How much of each region of a cell the pen covers, for every character, region by region. */
export function coverages(): Float32Array[] {
  const { x: columns, y: rows } = SAMPLES;
  const each = (columns / REGIONS.x) * (rows / REGIONS.y);
  return PIECES.map((pieces) => {
    const covered = new Float32Array(16);
    for (let i = 0; i < columns * rows; i++) {
      const [column, row] = [i % columns, Math.floor(i / columns)];
      const x = ((column + 0.5) / columns) * CELL.width;
      const y = ((row + 0.5) / rows) * CELL.height;
      let nearest = Infinity;
      for (const [ax, ay, bx, by, fat] of pieces) {
        const [dx, dy] = [bx - ax, by - ay];
        const along = ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy || 1);
        const t = Math.min(1, Math.max(0, along));
        nearest = Math.min(nearest, Math.hypot(x - ax - dx * t, y - ay - dy * t) - fat);
      }
      const ink = Math.min(1, Math.max(0, 0.5 + (PEN - nearest) / (CELL.width / columns)));
      const region =
        Math.floor((column * REGIONS.x) / columns) +
        Math.floor((row * REGIONS.y) / rows) * REGIONS.x;
      covered[region]! += ink / each;
    }
    return covered;
  });
}

/** Characters side by side in the atlas, rows of them, and texels to a cell. */
const ATLAS = { columns: 16, rows: 6, width: 40, height: 72 };
/** The farthest distance the atlas tells apart, in the strokes' units. */
const FAR = 4;

const Piece = d.struct({ start: d.vec2f, end: d.vec2f, fat: d.f32 });

/** Bakes the face, and returns what a shader reads it with. */
export function createFace(root: TgpuRoot) {
  const all = PIECES.flat();
  const pieces = root.createReadonly(
    d.arrayOf(Piece, all.length),
    all.map(([ax, ay, bx, by, fat]) => ({ start: d.vec2f(ax, ay), end: d.vec2f(bx, by), fat })),
  );
  let start = 0;
  const spans = root.createReadonly(
    d.arrayOf(d.vec2u, GLYPHS + 1),
    [...PIECES, []].map((list) => d.vec2u(start, (start += list.length))),
  );
  const atlas = root
    .createTexture({
      size: [ATLAS.columns * ATLAS.width, ATLAS.rows * ATLAS.height],
      format: 'r16float',
    })
    .$usage('sampled', 'render');
  const view = atlas.createView();
  const linear = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  const baking = images.baker(root, atlas, {
    texel: (uv) => {
      'use gpu';
      const at = uv * d.vec2f(ATLAS.columns, ATLAS.rows);
      const tile = std.floor(at);
      const glyph = d.u32(tile.x + tile.y * ATLAS.columns);
      const p = (at - tile) * d.vec2f(CELL.width, CELL.height);
      let nearest = d.f32(FAR);
      const span = spans.$[std.min(glyph, GLYPHS)];
      for (let i = span.x; i < span.y; i++) {
        const piece = pieces.$[i];
        const along = piece.end - piece.start;
        const t = std.saturate(
          std.dot(p - piece.start, along) / std.max(std.dot(along, along), 0.0001),
        );
        nearest = std.min(nearest, std.length(p - piece.start - along * t) - piece.fat);
      }
      return d.vec4f(nearest, 0, 0, 1);
    },
  });

  return {
    baking,
    /**
     * Distance from the middle of the pen's line, in the strokes' units, at a point of a cell from
     * 0 to 1. Less than the pen's half width is ink.
     */
    strokeAt: (glyph: number, point: d.v2f) => {
      'use gpu';
      const texel = d.vec2f(ATLAS.width, ATLAS.height);
      const inside = std.clamp(point * texel, d.vec2f(0.5), texel - 0.5);
      const tile = d.vec2f(d.f32(glyph % ATLAS.columns), std.floor(d.f32(glyph) / ATLAS.columns));
      const uv = (tile * texel + inside) / (texel * d.vec2f(ATLAS.columns, ATLAS.rows));
      return std.textureSampleLevel(view.$, linear.$, uv, 0).x;
    },
  };
}

export type Face = ReturnType<typeof createFace>;
