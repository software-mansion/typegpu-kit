// The digits as strokes on the wall, each cut into convex pieces that together cover the glyph.
// Plain numbers, so tests and the sculpture read them without a GPU

/** A point on the wall, in world units. */
export type Point = readonly [x: number, y: number];
/** One convex piece of a glyph, its outline in order round it. */
export type Piece = readonly Point[];

/** Pieces every digit is cut into, so any stone of one digit can serve in the next. */
export const PIECES = 11;
/** Stones of a clock face: four digits and the colon's two dots. */
export const STONES = 4 * PIECES + 2;

/** Stroke width and corner cut in glyph units, where a glyph's strokes run from 0 to 1 by 0 to 2. */
const STROKE = 0.44;
const CUT = 0.3;
/** How far a piece runs under its neighbours, so no light leaks between two stones. */
const OVERLAP = 0.06;
/** Glyph units from one digit's strokes to the next one's, and round the colon. */
const ADVANCE = 1.72;
const COLON = 1.2;
/** Glyph units from one row to the next, when the hours stand on the minutes. */
const ROW = 3.5;
const DOT = 0.27;

/** Where a stroke that runs off the bottom ends. */
const END = STROKE / 2;
/** How far in the 3 and the 8 narrow at the waist. */
const WAIST = 0.12;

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
      [1 - WAIST, 1.03],
      [1, CUT],
      [R, 0],
      [L, 0],
      [0, CUT],
    ],
    [
      [0.35, 1.03],
      [1 - WAIST, 1.03],
    ],
  ],
  [
    [
      [0.74, -END],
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
      [0.24, -0.3],
    ],
  ],
  [
    [
      [L, 0],
      [R, 0],
      [1, CUT],
      [1 - WAIST, 1.03],
      [1, 2 - CUT],
      [R, 2],
      [L, 2],
      [0, 2 - CUT],
      [WAIST, 1.03],
      [0, CUT],
      [L, 0],
    ],
    [
      [WAIST, 1.03],
      [1 - WAIST, 1.03],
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
  const reach = 2 / (x * x + y * y);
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
      if (bend(from, to, next) > 0) lap(right[1]!, to, next, right, true);
      else lap(left[0]!, to, next, left, false);
    }
    if (before) {
      if (bend(before, from, to) > 0) lap(right[0]!, from, before, right, false);
      else lap(left.at(-1)!, from, before, left, true);
    }
    return [...right, ...left];
  });
}

const between = (a: Point, b: Point, t: number): Point => [
  a[0] + (b[0] - a[0]) * t,
  a[1] + (b[1] - a[1]) * t,
];
/** Keeps the part of a piece where `x × nx + y × ny` is at most `most`. */
function clip(piece: Piece, nx: number, ny: number, most: number): Point[] {
  return piece.flatMap((from, i) => {
    const to = piece[(i + 1) % piece.length]!;
    const a = from[0] * nx + from[1] * ny - most;
    const b = to[0] * nx + to[1] * ny - most;
    return [
      ...(a <= 0 ? [from] : []),
      ...(a <= 0 !== b <= 0 ? [between(from, to, a / (a - b))] : []),
    ];
  });
}

/** The two corners of a piece farthest apart, and how far. */
function span(piece: Piece) {
  let widest = { x: 0, y: 0, middle: piece[0]!, length: 0 };
  for (const from of piece) {
    for (const to of piece) {
      const [x, y] = [to[0] - from[0], to[1] - from[1]];
      const length = Math.hypot(x, y);
      if (length > widest.length + 1e-6) {
        widest = { x: x / length, y: y / length, middle: between(from, to, 0.5), length };
      }
    }
  }
  return widest;
}

/** Cuts the longest piece in two, across its length, until there are `PIECES`. */
function split(whole: readonly Piece[]): Piece[] {
  const pieces = [...whole];
  while (pieces.length < PIECES) {
    const lengths = pieces.map((piece) => span(piece).length);
    const longest = lengths.indexOf(Math.max(...lengths));
    const piece = pieces[longest]!;
    const { x, y, middle } = span(piece);
    const at = middle[0] * x + middle[1] * y;
    const lap = OVERLAP / 2;
    pieces.splice(longest, 1, clip(piece, x, y, at + lap), clip(piece, -x, -y, lap - at));
  }
  return pieces;
}

const TOP = 2 + STROKE / 2;
const cuts = GLYPHS.map((lines) =>
  split(lines.flatMap(cut).map((piece) => clip(clip(piece, 0, 1, TOP), 0, -1, STROKE / 2))),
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

/** The pieces of a time: `PIECES` for each digit in reading order, then the colon's two dots. */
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
  // The dots stand between the digits, or between the rows, where they are smaller
  const dots: Point[] = stacked
    ? [
        [0, -0.27],
        [0, 0.27],
      ]
    : [
        [left + ADVANCE + COLON + 0.5, low + 0.5],
        [left + ADVANCE + COLON + 0.5, low + 1.5],
      ];
  const dot = stacked ? 0.2 : DOT;
  const round = Array.from({ length: 8 }, (_, i): Point => {
    const angle = ((i + 0.5) / 8) * Math.PI * 2;
    return [Math.cos(angle) * dot, Math.sin(angle) * dot];
  });
  for (const [x, y] of dots) pieces.push(place(round, x, y));
  return pieces;
}
