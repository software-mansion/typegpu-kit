// The digits as strokes on the wall, each cut into convex pieces that together cover the glyph.
// Plain numbers, so tests and the sculpture read them without a GPU

/** A point on the wall, in world units. */
export type Point = readonly [x: number, y: number];
/** One convex piece of a glyph, its outline in order round it. */
export type Piece = readonly Point[];

/** Pieces every digit is cut into, so any stone of one digit can serve in the next. */
export const PIECES = 10;
/** Stones of a clock face: four digits, and the colon's two dots. */
export const STONES = 4 * PIECES + 2;

/** Stroke width and corner cut in glyph units, where a glyph's strokes run from 0 to 1 by 0 to 2. */
const STROKE = 0.44;
const CUT = 0.3;
/** How far a piece runs under its neighbours, so no light leaks between two stones. */
const OVERLAP = 0.06;
/** Bend under which two runs count as one straight line. */
const STRAIGHT = 1e-6;
/** Longest a mitred corner may reach, in stroke half-widths. */
const MITRE = 2.2;
/** Glyph units from one digit's strokes to the next one's, and round the colon. */
const ADVANCE = 1.72;
const COLON = 1.2;
/** Glyph units from one row to the next, when the hours stand on the minutes. */
const ROW = 3.2;
const DOT = 0.27;

const [L, R] = [CUT, 1 - CUT];
/** Each digit's strokes: lines of points through the middle of the stroke. */
const GLYPHS: readonly (readonly Piece[])[] = [
  [
    [
      [L, 0],
      [R, 0],
      [1, CUT],
      [1, 2 - CUT],
      [R, 2],
      [L, 2],
      [0, 2 - CUT],
      [0, CUT],
      [L, 0],
    ],
  ],
  [
    [
      [0.02, 1.5],
      [0.55, 2],
      [0.55, 0],
    ],
    [
      [0, 0],
      [1.1, 0],
    ],
  ],
  [
    [
      [0, 1.6],
      [0, 2 - CUT],
      [L, 2],
      [R, 2],
      [1, 2 - CUT],
      [1, 1.2],
      [0.05, 0],
      [1.08, 0],
    ],
  ],
  [
    [
      [0, 2 - CUT],
      [L, 2],
      [R, 2],
      [1, 2 - CUT],
      [1, CUT],
      [R, 0],
      [L, 0],
      [0, CUT],
    ],
    [
      [0.35, 1.03],
      [1, 1.03],
    ],
  ],
  [
    [
      [0.74, 0],
      [0.74, 2],
      [0, 0.62],
      [1.16, 0.62],
    ],
  ],
  [
    [
      [1.04, 2],
      [0.04, 2],
      [0, 1.2],
      [R, 1.2],
      [1, 1.2 - CUT],
      [1, CUT],
      [R, 0],
      [L, 0],
      [0, CUT],
    ],
  ],
  [
    [
      [1, 2 - CUT],
      [R, 2],
      [L, 2],
      [0, 2 - CUT],
      [0, CUT],
      [L, 0],
      [R, 0],
      [1, CUT],
      [1, 1.14 - CUT],
      [R, 1.14],
      [0, 1.14],
    ],
  ],
  [
    [
      [-0.04, 2],
      [1, 2],
      [0.34, 0],
    ],
  ],
  [
    [
      [L, 0],
      [R, 0],
      [1, CUT],
      [1, 2 - CUT],
      [R, 2],
      [L, 2],
      [0, 2 - CUT],
      [0, CUT],
      [L, 0],
    ],
    [
      [0, 1.03],
      [1, 1.03],
    ],
  ],
  [
    [
      [0, CUT],
      [L, 0],
      [R, 0],
      [1, CUT],
      [1, 2 - CUT],
      [R, 2],
      [L, 2],
      [0, 2 - CUT],
      [0, 0.86 + CUT],
      [L, 0.86],
      [1, 0.86],
    ],
  ],
];

const isLoop = (line: Piece) => line[0]![0] === line.at(-1)![0] && line[0]![1] === line.at(-1)![1];

/** The offset from a stroke's middle to its left edge at point `i`, mitred between its two runs. */
function edge(line: Piece, i: number): Point {
  const closed = isLoop(line);
  const last = line.length - 1;
  const before = i > 0 ? i - 1 : closed ? last - 1 : undefined;
  const after = i < last ? i + 1 : closed ? 1 : undefined;
  const normal = (from: number, to: number): Point => {
    const x = line[to]![0] - line[from]![0];
    const y = line[to]![1] - line[from]![1];
    const length = Math.hypot(x, y);
    return [-y / length, x / length];
  };
  const a = before === undefined ? normal(i, after!) : normal(before, i);
  const b = after === undefined ? a : normal(i, after);
  const x = a[0] + b[0];
  const y = a[1] + b[1];
  const reach = Math.min(2 / (x * x + y * y), MITRE / Math.hypot(x, y));
  return [(x * reach * STROKE) / 2, (y * reach * STROKE) / 2];
}

/**
 * Cuts a stroke into a piece per run. At a corner each piece keeps its share of the mitre and
 * reaches a little along the outside of the next run, which closes the seam without an ear.
 */
function cut(line: Piece): Point[][] {
  return line.slice(1).map((to, i) => {
    const from = line[i]!;
    const [ax, ay] = edge(line, i);
    const [bx, by] = edge(line, i + 1);
    const right: Point[] = [
      [from[0] - ax, from[1] - ay],
      [to[0] - bx, to[1] - by],
    ];
    const left: Point[] = [
      [to[0] + bx, to[1] + by],
      [from[0] + ax, from[1] + ay],
    ];
    const lap = (
      point: Point,
      at: Point,
      other: Point | undefined,
      side: Point[],
      end: boolean,
    ) => {
      if (!other) return;
      const x = other[0] - at[0];
      const y = other[1] - at[1];
      const length = Math.hypot(x, y) / OVERLAP;
      const more: Point = [point[0] + x / length, point[1] + y / length];
      if (end) side.push(more);
      else side.unshift(more);
    };
    const next = line[i + 2] ?? (isLoop(line) ? line[1] : undefined);
    const before = line[i - 1] ?? (isLoop(line) ? line.at(-2) : undefined);
    /** Above 0 where the stroke turns left. */
    const bend = (p: Point, q: Point, r: Point) =>
      (q[0] - p[0]) * (r[1] - q[1]) - (q[1] - p[1]) * (r[0] - q[0]);
    if (next) {
      const way = bend(from, to, next);
      if (way > -STRAIGHT) lap(right[1]!, to, next, right, true);
      if (way < STRAIGHT) lap(left[0]!, to, next, left, false);
    }
    if (before) {
      const way = bend(before, from, to);
      if (way > -STRAIGHT) lap(right[0]!, from, before, right, false);
      if (way < STRAIGHT) lap(left.at(-1)!, from, before, left, true);
    }
    return [...right, ...left];
  });
}

/** Cuts off what a piece has above `high` (`way` 1) or below it (`way` -1). */
function trim(piece: Piece, high: number, way: 1 | -1): Point[] {
  return piece.flatMap((from, i) => {
    const to = piece[(i + 1) % piece.length]!;
    const inside = (from[1] - high) * way <= 0;
    const crosses = inside !== (to[1] - high) * way <= 0;
    const t = (high - from[1]) / (to[1] - from[1]);
    return [...(inside ? [from] : []), ...(crosses ? [between(from, to, t)] : [])];
  });
}

const between = (a: Point, b: Point, t: number): Point => [
  a[0] + (b[0] - a[0]) * t,
  a[1] + (b[1] - a[1]) * t,
];
/** Cuts the longest runs of the strokes in half until they make `PIECES` pieces. */
function split(lines: readonly Piece[]): Piece[] {
  const all = lines.map((line) => [...line]);
  const runs = () => all.reduce((sum, line) => sum + line.length - 1, 0);
  while (runs() < PIECES) {
    let best = { line: 0, run: 0, length: 0 };
    all.forEach((line, i) =>
      line.slice(1).forEach((to, run) => {
        const length = Math.hypot(to[0] - line[run]![0], to[1] - line[run]![1]);
        if (length > best.length + 1e-6) best = { line: i, run, length };
      }),
    );
    const line = all[best.line]!;
    line.splice(best.run + 1, 0, between(line[best.run]!, line[best.run + 1]!, 0.5));
  }
  return all;
}

const TOP = 2 + STROKE / 2;
const cuts = GLYPHS.map((lines) =>
  split(lines)
    .flatMap(cut)
    .map((piece) => trim(trim(piece, TOP, 1), -STROKE / 2, -1)),
);

/** Where the time stands on the wall. */
export interface Face {
  /** Middle of the time, in world units. */
  readonly center: Point;
  /** World units per glyph unit. */
  readonly scale: number;
  /** Stands the hours on the minutes, for a narrow screen. */
  readonly stacked: boolean;
}

/** Width and height of the time in glyph units, edge to edge. */
export const sizeOf = (stacked: boolean): Point =>
  stacked
    ? [ADVANCE + 1 + STROKE, ROW + 2 + STROKE]
    : [2 * ADVANCE + 2 * COLON + 1 + STROKE, 2 + STROKE];

/** The 42 pieces of a time: ten for each digit in reading order, then the colon's two dots. */
export function piecesOf(hours: number, minutes: number, face: Face): Piece[] {
  const { stacked, scale, center } = face;
  const digits = [Math.floor(hours / 10), hours % 10, Math.floor(minutes / 10), minutes % 10];
  const [width, height] = sizeOf(stacked);
  const left = STROKE / 2 - width / 2;
  const low = STROKE / 2 - height / 2;
  const at = stacked
    ? [
        [left, low + ROW],
        [left + ADVANCE, low + ROW],
        [left, low],
        [left + ADVANCE, low],
      ]
    : [
        [left, low],
        [left + ADVANCE, low],
        [left + ADVANCE + 2 * COLON, low],
        [left + 2 * ADVANCE + 2 * COLON, low],
      ];
  const place = (piece: Piece, x: number, y: number): Piece =>
    piece.map(([px, py]) => [center[0] + (px + x) * scale, center[1] + (py + y) * scale]);

  const pieces = digits.flatMap((digit, i) =>
    cuts[digit]!.map((piece) => place(piece, at[i]![0]!, at[i]![1]!)),
  );
  // The dots stand between the digits, or side by side between the rows
  const dots: Point[] = stacked
    ? [
        [-DOT * 1.2, 0],
        [DOT * 1.2, 0],
      ]
    : [
        [left + ADVANCE + COLON + 0.5, low + 0.5],
        [left + ADVANCE + COLON + 0.5, low + 1.5],
      ];
  const round = Array.from({ length: 8 }, (_, i): Point => {
    const angle = ((i + 0.5) / 8) * Math.PI * 2;
    return [Math.cos(angle) * DOT, Math.sin(angle) * DOT];
  });
  for (const [x, y] of dots) pieces.push(place(round, x, y));
  return pieces;
}
