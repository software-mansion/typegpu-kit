// The printer's lettering: capitals cut from straight strokes on a 4 × 6 grid, drawn into a field
// of distances that stays sharp at any size

/** Each character's strokes, `x,y` from its top left, and its width if not 4. */
const GLYPHS: Record<string, readonly [string, number?]> = {
  A: ['0,6 0,1 1,0 3,0 4,1 4,6|0,3.6 4,3.6'],
  B: ['3,3 4,4 4,5 3,6 0,6 0,0 3,0 4,1 4,2 3,3 0,3'],
  C: ['4,1 3,0 1,0 0,1 0,5 1,6 3,6 4,5'],
  D: ['0,0 0,6 3,6 4,5 4,1 3,0 0,0'],
  E: ['3.6,0 0,0 0,6 3.6,6|0,3 3,3', 3.6],
  F: ['3.6,0 0,0 0,6|0,3 3,3', 3.6],
  G: ['4,1 3,0 1,0 0,1 0,5 1,6 3,6 4,5 4,3.2 2.4,3.2'],
  H: ['0,0 0,6|4,0 4,6|0,3 4,3'],
  I: ['0,0 0,6', 0],
  J: ['3.4,0 3.4,5 2.4,6 1,6 0,5', 3.4],
  K: ['0,0 0,6|4,0 0,3.6|1.5,2.4 4,6'],
  L: ['0,0 0,6 3.4,6', 3.4],
  M: ['0,6 0,0 2.5,3.4 5,0 5,6', 5],
  N: ['0,6 0,0 4,6 4,0'],
  O: ['1,0 3,0 4,1 4,5 3,6 1,6 0,5 0,1 1,0'],
  P: ['0,6 0,0 3,0 4,1 4,2.6 3,3.6 0,3.6'],
  Q: ['1,0 3,0 4,1 4,5 3,6 1,6 0,5 0,1 1,0|2.6,4.4 4.2,6.2'],
  R: ['0,6 0,0 3,0 4,1 4,2.4 3,3.4 0,3.4|2,3.4 4,6'],
  S: ['4,1 3,0 1,0 0,1 0,2 1,3 3,3 4,4 4,5 3,6 1,6 0,5'],
  T: ['0,0 4,0|2,0 2,6'],
  U: ['0,0 0,5 1,6 3,6 4,5 4,0'],
  V: ['0,0 2,6 4,0'],
  W: ['0,0 1.3,6 2.75,1.6 4.2,6 5.5,0', 5.5],
  X: ['0,0 4,6|4,0 0,6'],
  Y: ['0,0 2,3.2 4,0|2,3.2 2,6'],
  Z: ['0,0 4,0 0,6 4,6'],
  0: ['1,0 3,0 4,1 4,5 3,6 1,6 0,5 0,1 1,0'],
  1: ['0,1.2 1.4,0 1.4,6', 1.6],
  2: ['0,1 1,0 3,0 4,1 4,2 0,6 4,6'],
  3: ['0,0 4,0 2,2.4 3,2.4 4,3.4 4,5 3,6 1,6 0,5'],
  4: ['3,6 3,0 0,4.2 4,4.2'],
  5: ['3.8,0 0,0 0,2.6 3,2.6 4,3.6 4,5 3,6 0,6'],
  6: ['4,1 3,0 1,0 0,1 0,5 1,6 3,6 4,5 4,3.6 3,2.6 0,2.6'],
  7: ['0,0 4,0 1.6,6'],
  8: ['1,3 0,2 0,1 1,0 3,0 4,1 4,2 3,3 1,3 0,4 0,5 1,6 3,6 4,5 4,4 3,3'],
  9: ['4,3.4 1,3.4 0,2.4 0,1 1,0 3,0 4,1 4,5 3,6 0,6'],
  '/': ['3,0 0,6', 3],
  ':': ['0,1.8 0,2|0,4.4 0,4.6', 0],
  '.': ['0,5.9 0,6', 0],
  '-': ['0,3 2.4,3', 2.4],
  ' ': ['', 1],
};

type Line = readonly [number, number, number, number];

const linesOf = (strokes: string) =>
  strokes.split('|').flatMap((stroke) => {
    const points = stroke.split(' ').map((point) => point.split(',').map(Number));
    return points.slice(1).map(([x, y], k): Line => [points[k]![0]!, points[k]![1]!, x!, y!]);
  });

const LINES = Object.fromEntries(
  Object.entries(GLYPHS).map(([glyph, [strokes, width = 4]]) => [
    glyph,
    { lines: strokes ? linesOf(strokes) : [], width },
  ]),
);

/** How far from an edge, in dots, the field still tells the distance. */
export const REACH = 3;

/** How wide a text runs, in dots, `size` dots tall. */
const measure = (text: string, size: number, spacing: number) =>
  [...text].reduce(
    (sum, glyph, k) => sum + (LINES[glyph]!.width * size) / 6 + (k ? spacing : 0),
    0,
  );

/**
 * A page of `width × height` dots kept as distances to the ink's edge: 128 on it, more inside.
 * `scale` samples a dot takes along each side.
 */
export function createPage(width: number, height: number, scale: number) {
  const columns = width * scale;
  const rows = height * scale;
  const field = new Uint8Array(columns * rows);

  /** Draws a stroke `weight` dots wide with round ends. */
  const line = (x0: number, y0: number, x1: number, y1: number, weight: number) => {
    const reach = weight / 2 + REACH;
    const left = Math.max(0, Math.floor((Math.min(x0, x1) - reach) * scale));
    const right = Math.min(columns - 1, Math.ceil((Math.max(x0, x1) + reach) * scale));
    const top = Math.max(0, Math.floor((Math.min(y0, y1) - reach) * scale));
    const bottom = Math.min(rows - 1, Math.ceil((Math.max(y0, y1) + reach) * scale));
    const dx = x1 - x0;
    const dy = y1 - y0;
    const long = dx * dx + dy * dy || 1e-9;
    for (let row = top; row <= bottom; row++) {
      const y = (row + 0.5) / scale - y0;
      for (let column = left; column <= right; column++) {
        const x = (column + 0.5) / scale - x0;
        const t = Math.min(Math.max((x * dx + y * dy) / long, 0), 1);
        const inside = weight / 2 - Math.hypot(x - dx * t, y - dy * t);
        const value = Math.min(Math.max(128 + (inside / REACH) * 127, 0), 255);
        const at = row * columns + column;
        if (value > field[at]!) field[at] = value;
      }
    }
  };

  /** Sets a line of capitals with its top left at `x` and `y`, stretched across by `wide`. */
  const text = (
    words: string,
    x: number,
    y: number,
    options: { size: number; weight: number; spacing: number; wide?: number },
  ) => {
    const { size, weight, spacing, wide = 1 } = options;
    const unit = size / 6;
    let pen = x;
    for (const glyph of words) {
      const letter = LINES[glyph]!;
      for (const [x0, y0, x1, y1] of letter.lines) {
        line(pen + x0 * unit * wide, y + y0 * unit, pen + x1 * unit * wide, y + y1 * unit, weight);
      }
      pen += letter.width * unit * wide + spacing;
    }
  };

  /** Sets a line of capitals from `left` to `right`, widened to fill it. */
  const justify = (
    words: string,
    left: number,
    right: number,
    y: number,
    options: { size: number; weight: number; spacing: number },
  ) => {
    const { size, weight } = options;
    const letters = measure(words, size, 0);
    const gaps = words.length - 1;
    const room = right - left - weight;
    // A short line spreads its letters once they are as wide as they were drawn
    const wide = Math.min((room - options.spacing * gaps) / letters, 1);
    const spacing = (room - letters * wide) / gaps;
    text(words, left + weight / 2, y, { ...options, wide, spacing });
  };

  const box = (left: number, top: number, right: number, bottom: number, weight: number) => {
    line(left, top, right, top, weight);
    line(right, top, right, bottom, weight);
    line(right, bottom, left, bottom, weight);
    line(left, bottom, left, top, weight);
  };

  return { columns, rows, field, line, box, text, justify, measure };
}
