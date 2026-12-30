// The shop's own typeface: every character as strokes on a 6 by 12 grid, so any cell can be printed
// in any weight. Read on the CPU once, as distances to print from and coverage to match against

/** Strokes as SVG-like paths of M, L and Q, x to the right and y down, with the baseline at 9. */
const PATHS: Readonly<Record<string, string>> = {
  '!': 'M3 2L3 6.3M3 8.8L3 8.9',
  '"': 'M2 2L2 4M4 2L4 4',
  '#': 'M2.2 2.4L1.6 8.8M4.4 2.4L3.8 8.8M.8 4.4L5.3 4.4M.7 6.9L5.2 6.9',
  $: 'M4.9 3.4Q4.4 2.4 3 2.4Q1.1 2.4 1.1 4Q1.1 5.2 3 5.5Q5 5.8 5 7.1Q5 8.6 3 8.6Q1.4 8.6 1 7.5M3 1.2L3 9.8',
  '%': 'M1.7 2.4Q.8 2.4 .8 3.5Q.8 4.6 1.7 4.6Q2.6 4.6 2.6 3.5Q2.6 2.4 1.7 2.4M4.3 6.8Q3.4 6.8 3.4 7.9Q3.4 9 4.3 9Q5.2 9 5.2 7.9Q5.2 6.8 4.3 6.8M4.9 2.4L1.1 9',
  '&': 'M5 9L1.9 4.4Q1.2 2 2.9 2Q4.4 2.1 4 3.6Q3.6 4.6 2.2 5.5Q1 6.3 1 7.3Q1 9 2.7 9Q4.6 9 5 6',
  "'": 'M3 2L3 4',
  '(': 'M4.2 1.4Q1.8 3.4 1.8 6Q1.8 8.6 4.2 10.6',
  ')': 'M1.8 1.4Q4.2 3.4 4.2 6Q4.2 8.6 1.8 10.6',
  '*': 'M3 3L3 7.4M1.1 4.1L4.9 6.3M4.9 4.1L1.1 6.3',
  '+': 'M3 3.4L3 8M.8 5.7L5.2 5.7',
  ',': 'M3.1 8.6L2.4 10.6',
  '-': 'M1 5.8L5 5.8',
  '.': 'M3 8.8L3 8.9',
  '/': 'M5 1.4L1 10.2',
  '0': 'M3 2Q1 2 1 4.4L1 6.6Q1 9 3 9Q5 9 5 6.6L5 4.4Q5 2 3 2M2.2 7L3.8 4',
  '1': 'M1.4 3.6L3.2 2L3.2 9M1.4 9L5 9',
  '2': 'M1.1 3.6Q1.4 2 3 2Q4.9 2 4.9 3.9Q4.9 5 3.6 6.3L1.1 9L5 9',
  '3': 'M1.2 2L4.8 2L2.8 4.8Q5 4.8 5 6.9Q5 9 2.9 9Q1.5 9 1 7.8',
  '4': 'M3.8 2L1 6.8L5.2 6.8M4.2 5L4.2 9',
  '5': 'M4.7 2L1.5 2L1.2 5.2Q2 4.6 3 4.6Q5 4.6 5 6.7Q5 9 2.9 9Q1.5 9 1 8',
  '6': 'M4.3 2Q1 3.6 1 6.7Q1 9 3 9Q5 9 5 6.9Q5 4.9 3.1 4.9Q1.5 4.9 1 6.6',
  '7': 'M1 2L5 2L2.4 9',
  '8': 'M3 2Q1.3 2 1.3 3.7Q1.3 5.3 3 5.3Q5 5.3 5 7.2Q5 9 3 9Q1 9 1 7.2Q1 5.3 3 5.3Q4.7 5.3 4.7 3.7Q4.7 2 3 2',
  '9': 'M1.7 9Q5 7.4 5 4.3Q5 2 3 2Q1 2 1 4.1Q1 6.1 2.9 6.1Q4.5 6.1 5 4.4',
  ':': 'M3 5L3 5.1M3 8.8L3 8.9',
  ';': 'M3.1 5L3.1 5.1M3.1 8.6L2.4 10.6',
  '<': 'M4.8 3.2L1.2 5.8L4.8 8.4',
  '=': 'M1 4.6L5 4.6M1 7L5 7',
  '>': 'M1.2 3.2L4.8 5.8L1.2 8.4',
  '?': 'M1.2 3.6Q1.5 2 3 2Q4.8 2 4.8 3.7Q4.8 5 3 6L3 6.6M3 8.8L3 8.9',
  '@': 'M3.9 4.8L3.9 6.6Q4.2 7.4 4.8 7Q5.3 6.4 5.3 5Q5.3 2 3.1 2Q.7 2 .7 5.6Q.7 9.4 3.3 9.4L4.6 9.1M3.9 5.8Q3.7 4.4 2.9 4.4Q2 4.4 2 5.8Q2 7.2 2.9 7.2Q3.7 7.2 3.9 5.8',
  A: 'M1 9L3 2L5 9M1.8 6.6L4.2 6.6',
  B: 'M1 2L1 9L3.4 9Q5 9 5 7.2Q5 5.4 3.4 5.4L1 5.4M1 2L3.2 2Q4.7 2 4.7 3.7Q4.7 5.4 3.2 5.4',
  C: 'M5 3.2Q4.4 2 3.1 2Q1 2 1 4.4L1 6.6Q1 9 3.1 9Q4.4 9 5 7.8',
  D: 'M1 2L1 9L2.7 9Q5 9 5 6.5L5 4.5Q5 2 2.7 2L1 2',
  E: 'M5 2L1 2L1 9L5 9M1 5.4L4.3 5.4',
  F: 'M5 2L1 2L1 9M1 5.5L4.3 5.5',
  G: 'M4.9 3.1Q4.3 2 3.1 2Q1 2 1 4.4L1 6.6Q1 9 3.1 9Q5 9 5 7L5 5.7L3.4 5.7',
  H: 'M1 2L1 9M5 2L5 9M1 5.5L5 5.5',
  I: 'M1.5 2L4.5 2M3 2L3 9M1.5 9L4.5 9',
  J: 'M2 2L4.6 2L4.6 7Q4.6 9 2.8 9Q1 9 1 7.2',
  K: 'M1 2L1 9M5 2L1 6M2.5 4.8L5 9',
  L: 'M1 2L1 9L5 9',
  M: 'M1 9L1 2L3 5.5L5 2L5 9',
  N: 'M1 9L1 2L5 9L5 2',
  O: 'M3 2Q1 2 1 4.4L1 6.6Q1 9 3 9Q5 9 5 6.6L5 4.4Q5 2 3 2',
  P: 'M1 9L1 2L3.2 2Q5 2 5 4Q5 6 3.2 6L1 6',
  Q: 'M3 2Q1 2 1 4.4L1 6.6Q1 9 3 9Q5 9 5 6.6L5 4.4Q5 2 3 2M3.4 7L5 9.6',
  R: 'M1 9L1 2L3.2 2Q5 2 5 4Q5 6 3.2 6L1 6M3 6L5 9',
  S: 'M4.9 3.2Q4.4 2 3 2Q1.1 2 1.1 3.8Q1.1 5.2 3 5.5Q5 5.8 5 7.3Q5 9 3 9Q1.4 9 1 7.7',
  T: 'M.8 2L5.2 2M3 2L3 9',
  U: 'M1 2L1 6.8Q1 9 3 9Q5 9 5 6.8L5 2',
  V: 'M1 2L3 9L5 2',
  W: 'M.8 2L1.8 9L3 5L4.2 9L5.2 2',
  X: 'M1 2L5 9M5 2L1 9',
  Y: 'M1 2L3 5.6L5 2M3 5.6L3 9',
  Z: 'M1 2L5 2L1 9L5 9',
  '[': 'M4.2 1.4L2.2 1.4L2.2 10.6L4.2 10.6',
  '\\': 'M1 1.4L5 10.2',
  ']': 'M1.8 1.4L3.8 1.4L3.8 10.6L1.8 10.6',
  '^': 'M1.2 4.6L3 2L4.8 4.6',
  _: 'M.6 10.4L5.4 10.4',
  '`': 'M2.2 1.8L3.6 3.4',
  a: 'M1.5 4.9Q2.2 4.4 3.1 4.4Q4.8 4.4 4.8 6L4.8 9M4.8 6.5L3 6.5Q1 6.5 1 7.8Q1 9 2.7 9Q4.3 9 4.8 7.8',
  b: 'M1 2L1 9M1 6.2Q1.5 4.4 3.1 4.4Q5 4.4 5 6.7Q5 9 3.1 9Q1.5 9 1 7.2',
  c: 'M4.8 5.4Q4.3 4.4 3.1 4.4Q1 4.4 1 6.7Q1 9 3.1 9Q4.3 9 4.8 8',
  d: 'M5 2L5 9M5 6.2Q4.5 4.4 2.9 4.4Q1 4.4 1 6.7Q1 9 2.9 9Q4.5 9 5 7.2',
  e: 'M1 6.6L5 6.6Q5 4.4 3 4.4Q1 4.4 1 6.7Q1 9 3.1 9Q4.3 9 4.8 8.1',
  f: 'M4.8 2.3Q2.6 1.6 2.6 3.8L2.6 9M1.2 4.7L4.5 4.7',
  g: 'M5 4.4L5 9.4Q5 11.2 3 11.2Q1.7 11.2 1.2 10.5M5 6.2Q4.5 4.4 2.9 4.4Q1 4.4 1 6.6Q1 8.8 2.9 8.8Q4.5 8.8 5 7',
  h: 'M1 2L1 9M1 6.2Q1.6 4.4 3.1 4.4Q5 4.4 5 6.4L5 9',
  i: 'M3 2.4L3 2.5M1.8 4.6L3 4.6L3 9M1.5 9L4.5 9',
  j: 'M3.8 2.4L3.8 2.5M2.4 4.6L3.8 4.6L3.8 9.4Q3.8 11.2 1.4 11',
  k: 'M1 2L1 9M4.6 4.6L1 7.2M2.5 6.2L5 9',
  l: 'M1.8 2L3 2L3 7.6Q3 9 4.6 9',
  m: 'M.8 4.5L.8 9M.8 5.6Q1.2 4.4 2 4.4Q3 4.4 3 5.8L3 9M3 5.6Q3.4 4.4 4.2 4.4Q5.2 4.4 5.2 5.8L5.2 9',
  n: 'M1 4.5L1 9M1 6.2Q1.6 4.4 3.1 4.4Q5 4.4 5 6.4L5 9',
  o: 'M3 4.4Q1 4.4 1 6.7Q1 9 3 9Q5 9 5 6.7Q5 4.4 3 4.4',
  p: 'M1 4.4L1 11.2M1 6.2Q1.5 4.4 3.1 4.4Q5 4.4 5 6.7Q5 9 3.1 9Q1.5 9 1 7.2',
  q: 'M5 4.4L5 11.2M5 6.2Q4.5 4.4 2.9 4.4Q1 4.4 1 6.7Q1 9 2.9 9Q4.5 9 5 7.2',
  r: 'M1.6 4.5L1.6 9M1.6 6.4Q2.2 4.4 4.8 4.6',
  s: 'M4.7 5.3Q4.2 4.4 3 4.4Q1.3 4.4 1.3 5.5Q1.3 6.5 3 6.7Q4.8 6.9 4.8 7.9Q4.8 9 3 9Q1.6 9 1.1 8',
  t: 'M2.4 2.6L2.4 7.4Q2.4 9 3.8 9L4.7 8.9M1 4.6L4.6 4.6',
  u: 'M1 4.4L1 7Q1 9 2.9 9Q4.4 9 5 7.2M5 4.4L5 9',
  v: 'M1 4.5L3 9L5 4.5',
  w: 'M.8 4.5L1.9 9L3 5.8L4.1 9L5.2 4.5',
  x: 'M1.1 4.5L4.9 9M4.9 4.5L1.1 9',
  y: 'M1 4.5L3.1 8.9M5 4.5L2.7 10.2Q2.2 11.3 1.1 11.1',
  z: 'M1.1 4.5L4.9 4.5L1.1 9L4.9 9',
  '{': 'M4.6 1.4Q2.8 1.4 2.8 3L2.8 4.6Q2.8 6 1.4 6Q2.8 6 2.8 7.4L2.8 9Q2.8 10.6 4.6 10.6',
  '|': 'M3 1.2L3 10.8',
  '}': 'M1.4 1.4Q3.2 1.4 3.2 3L3.2 4.6Q3.2 6 4.6 6Q3.2 6 3.2 7.4L3.2 9Q3.2 10.6 1.4 10.6',
  '~': 'M.9 6.4Q1.3 4.9 2.3 5Q3 5.2 3.7 5.9Q4.7 6.6 5.1 5',
};

/** The printable ASCII characters, in order, so a character's glyph is its code less 32. */
export const GLYPHS = 95;
export const glyphOf = (character: string) => character.charCodeAt(0) - 32;

/** The part of the grid a cell shows, in grid units: all of its width, and these rows. */
export const CELL = { width: 6, top: 1, height: 10.4 };
/** Cell height over width. */
export const TALL = CELL.height / CELL.width;

/** Texels of one glyph in the atlas, glyphs in a row, and the grid units a full texel stands for. */
export const TILE = { width: 30, height: 52, across: 16, reach: 1.7 };
export const ATLAS = { width: TILE.width * TILE.across, height: TILE.height * 6 };

/** Stroke radii coverage is measured at, in grid units. */
export const WEIGHTS = [0.4, 0.62, 0.84] as const;

/** Overlapping regions a cell is compared in, across and down. */
export const REGIONS = { across: 3, down: 4, count: 12 };

type Segment = readonly [number, number, number, number];

function segmentsOf(path: string): Segment[] {
  const segments: Segment[] = [];
  let [x, y] = [0, 0];
  const line = (toX: number, toY: number) => {
    segments.push([x, y, toX, toY]);
    [x, y] = [toX, toY];
  };
  for (const [, command, rest] of path.matchAll(/([MLQ])([^MLQ]*)/g)) {
    const [a = 0, b = 0, c = 0, e = 0] = rest!.trim().split(/ +/).map(Number);
    if (command === 'M') [x, y] = [a, b];
    else if (command === 'L') line(a, b);
    else {
      const [fromX, fromY] = [x, y];
      for (let k = 1; k <= 6; k++) {
        const t = k / 6;
        const [p, q, r] = [(1 - t) ** 2, 2 * t * (1 - t), t * t];
        line(p * fromX + q * a + r * c, p * fromY + q * b + r * e);
      }
    }
  }
  return segments;
}

function distanceTo(segments: readonly Segment[], x: number, y: number) {
  let nearest = Infinity;
  for (const [ax, ay, bx, by] of segments) {
    const [dx, dy] = [bx - ax, by - ay];
    const t = Math.min(1, Math.max(0, ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy)));
    nearest = Math.min(nearest, Math.hypot(x - ax - dx * t, y - ay - dy * t));
  }
  return nearest;
}

/** How much region `k` weighs a point of the cell, both coordinates from 0 to 1. */
export function regionWeight(k: number, u: number, v: number) {
  const across = (u - ((k % REGIONS.across) + 0.5) / REGIONS.across) * 4.2;
  const down = (v - (Math.floor(k / REGIONS.across) + 0.5) / REGIONS.down) * 5.2;
  return Math.exp(-(across * across + down * down));
}

/**
 * The atlas of distances to each glyph's strokes, and each glyph's coverage of every region at each
 * weight, as a share of the fullest glyph's there.
 */
export function cast() {
  const atlas = new Uint8Array(ATLAS.width * ATLAS.height).fill(255);
  const coverage = new Float32Array(WEIGHTS.length * GLYPHS * REGIONS.count);
  const { width, height, across, reach } = TILE;
  const texel = CELL.width / width;

  const shares = Array.from({ length: REGIONS.count }, (_, k) => {
    const share = new Float32Array(width * height);
    let sum = 0;
    for (let i = 0; i < share.length; i++) {
      const [x, y] = [i % width, Math.floor(i / width)];
      share[i] = regionWeight(k, (x + 0.5) / width, (y + 0.5) / height);
      sum += share[i]!;
    }
    return share.map((one) => one / sum);
  });

  for (let glyph = 1; glyph < GLYPHS; glyph++) {
    const segments = segmentsOf(PATHS[String.fromCharCode(glyph + 32)] ?? '');
    const left = (glyph % across) * width;
    const top = Math.floor(glyph / across) * height;
    for (let i = 0; i < width * height; i++) {
      const [x, y] = [i % width, Math.floor(i / width)];
      const distance = distanceTo(segments, (x + 0.5) * texel, CELL.top + (y + 0.5) * texel);
      atlas[(top + y) * ATLAS.width + left + x] = Math.min(255, (distance / reach) * 255);
      for (const [w, radius] of WEIGHTS.entries()) {
        const ink = Math.min(1, Math.max(0, (radius - distance) / texel + 0.5));
        if (ink === 0) continue;
        for (let k = 0; k < REGIONS.count; k++)
          coverage[(w * GLYPHS + glyph) * REGIONS.count + k]! += ink * shares[k]![i]!;
      }
    }
  }

  // The fullest glyph of a region stands for full, or nothing would ever match a full cell
  for (const w of WEIGHTS.keys())
    for (let k = 0; k < REGIONS.count; k++) {
      let most = 0;
      for (let glyph = 0; glyph < GLYPHS; glyph++)
        most = Math.max(most, coverage[(w * GLYPHS + glyph) * REGIONS.count + k]!);
      for (let glyph = 0; glyph < GLYPHS; glyph++)
        coverage[(w * GLYPHS + glyph) * REGIONS.count + k]! /= most;
    }
  return { atlas, coverage };
}
