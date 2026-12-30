// The hyperbolic plane in the Poincaré disk, tiled by octagons with three at each corner: {8,3}
// in Schläfli's notation. Coxeter's reflection groups say which tilings exist, and his geometry is
// behind Escher's Circle Limit prints. Here the pixel is moved instead of the picture: half-turns
// about the edge midpoints of the middle octagon bring any point home.

import { d, std, tgpu } from 'typegpu';

/** Sides of a tile. */
const SIDES = 8;
/** cosh of twice the inradius h, from cosh h = cos(π/3) / sin(π/8); exactly 1 + √2. */
const COSH = 1 + Math.SQRT2;
/** cosh and sinh of the inradius. */
const COSH_IN = Math.sqrt((COSH + 1) / 2);
const SINH_IN = Math.sqrt((COSH - 1) / 2);
/** Disk radius of the middles of the eight neighbours: tanh h. */
export const NEIGHBOUR = SINH_IN / COSH_IN;
/** Disk radius of the middle tile's edge midpoints: tanh(h / 2). */
export const INRADIUS = SINH_IN / (COSH_IN + 1);
/** Most tiles a pixel crosses; a few reach the last whole pixel at the rim. */
const MOST = 9;

/**
 * Members are told apart by the middle of their tile as a hyperboloid vector over the integers
 * modulo this prime, where 2 has a square root. However far the photo is dragged and by any way
 * round, a tile keeps its number without rounding, where floating point would run out of digits
 * after a few dozen tiles. There are about a hundred million numbers to go round.
 */
const PRIME = 10007;

const power = (base: number, exponent: number) => {
  let result = 1;
  for (let b = base, e = exponent; e > 0; e >>= 1) {
    if (e & 1) result = (result * b) % PRIME;
    b = (b * b) % PRIME;
  }
  return result;
};
const wrap = (n: number) => ((n % PRIME) + PRIME) % PRIME;
/** √2 and √2/2 in the field. */
const ROOT = power(2, (PRIME + 1) / 4);
const HALF_ROOT = (ROOT * power(2, PRIME - 2)) % PRIME;
const FIELD_COSH = 1 + ROOT;
/** sinh² = 2 + 2√2. Space is measured in units of sinh, whose own root the field may lack. */
const FIELD_SINH_SQUARED = 2 + 2 * ROOT;
/** Cosines of the multiples of π/4 in the field. */
const COSINES = [1, HALF_ROOT, 0, -HALF_ROOT, -1, -HALF_ROOT, 0, HALF_ROOT];

type Row = readonly [number, number, number];
export type Matrix = readonly [Row, Row, Row];
const IDENTITY: Matrix = [
  [1, 0, 0],
  [0, 1, 0],
  [0, 0, 1],
];

/** The half-turn about the midpoint of edge `k`, over the field, rows first. */
const halfTurn = (k: number): Matrix => {
  const c = COSINES[k % SIDES]!;
  const s = COSINES[(k + 6) % SIDES]!;
  return [
    [wrap(-FIELD_COSH * wrap(c * c) - wrap(s * s)), wrap((1 - FIELD_COSH) * wrap(c * s)), wrap(c)],
    [wrap((1 - FIELD_COSH) * wrap(c * s)), wrap(-FIELD_COSH * wrap(s * s) - wrap(c * c)), wrap(s)],
    [wrap(-FIELD_SINH_SQUARED * wrap(c)), wrap(-FIELD_SINH_SQUARED * wrap(s)), wrap(FIELD_COSH)],
  ];
};
const TURNS = Array.from({ length: SIDES }, (_, k) => halfTurn(k));
const timesTurn = (m: Matrix, k: number): Matrix =>
  m.map((row) =>
    [0, 1, 2].map((j) => wrap(row.reduce((sum, v, i) => sum + v * TURNS[k]![i]![j]!, 0))),
  ) as unknown as Matrix;

/** A point of the disk, or a displacement. */
export type Point = readonly [x: number, y: number];
/** The isometry z ↦ (a z + b) / (b̄ z + ā), with |a|² - |b|² = 1. */
export interface Isometry {
  readonly a: Point;
  readonly b: Point;
}

const times = (p: Point, q: Point): Point => [p[0] * q[0] - p[1] * q[1], p[0] * q[1] + p[1] * q[0]];
const plus = (p: Point, q: Point): Point => [p[0] + q[0], p[1] + q[1]];
const bar = (p: Point): Point => [p[0], -p[1]];
const over = (p: Point, q: Point): Point => {
  const size = q[0] * q[0] + q[1] * q[1];
  const [x, y] = times(p, bar(q));
  return [x / size, y / size];
};

export const apply = ({ a, b }: Isometry, z: Point): Point =>
  over(plus(times(a, z), b), plus(times(bar(b), z), bar(a)));
export const inverse = ({ a, b }: Isometry): Isometry => ({ a: bar(a), b: [-b[0], -b[1]] });
/** `f` after `g`, scaled so rounding never builds up. */
export const after = (f: Isometry, g: Isometry): Isometry => {
  const a = plus(times(f.a, g.a), times(f.b, bar(g.b)));
  const b = plus(times(f.a, g.b), times(f.b, bar(g.a)));
  const size = Math.sqrt(a[0] * a[0] + a[1] * a[1] - b[0] * b[0] - b[1] * b[1]);
  return { a: [a[0] / size, a[1] / size], b: [b[0] / size, b[1] / size] };
};
/** The translation that takes the middle of the disk to `to`. */
export const translation = (to: Point): Isometry => {
  const size = Math.sqrt(1 - to[0] * to[0] - to[1] * to[1]);
  return { a: [1 / size, 0], b: [to[0] / size, to[1] / size] };
};
/** The translation along the line through `from` and `to` that takes one to the other. */
export const carry = (from: Point, to: Point): Isometry => {
  const there = translation(from);
  const back = inverse(there);
  return after(after(there, translation(apply(back, to))), back);
};

const direction = (k: number): Point => {
  const angle = (k * 2 * Math.PI) / SIDES;
  return [Math.cos(angle), Math.sin(angle)];
};
/** The half-turn about the midpoint of edge `k`, on the disk. */
const TURN_ISOMETRIES = Array.from({ length: SIDES }, (_, k): Isometry => {
  const [x, y] = direction(k);
  const size = 1 / Math.sqrt(1 - NEIGHBOUR * NEIGHBOUR);
  return { a: [0, -size], b: [-y * NEIGHBOUR * size, x * NEIGHBOUR * size] };
});

/** The edge of the middle tile that `z` lies beyond, or -1 inside it. */
const beyond = ([x, y]: Point) => {
  const k = (Math.round((Math.atan2(y, x) * SIDES) / (2 * Math.PI)) + SIDES) % SIDES;
  const [u, v] = direction(k);
  return (2 * (x * u + y * v)) / (1 + x * x + y * y) > NEIGHBOUR + 1e-9 ? k : -1;
};

/** Where the photo is: how to get from the disk on screen to the tile in its middle. */
export interface Place {
  /** From the screen's disk to the middle tile's own. */
  readonly view: Isometry;
  /** Which tile that is, as its group element over the field. */
  readonly tile: Matrix;
}
export const START: Place = { view: { a: [1, 0], b: [0, 0] }, tile: IDENTITY };

/**
 * Moves the content of the disk by `by`, then hands over to the tile now nearest the middle, so
 * the numbers stay small for ever. `turned` hears each half-turn, to move what else is kept in
 * the tile's own disk.
 */
export const moved = (place: Place, by: Isometry, turned: (by: Isometry) => void): Place => {
  let view = after(place.view, inverse(by));
  let { tile } = place;
  for (let i = 0; i < 64; i++) {
    const k = beyond(apply(view, [0, 0]));
    if (k < 0) break;
    const turn = TURN_ISOMETRIES[k]!;
    view = after(turn, view);
    tile = timesTurn(tile, k);
    turned(turn);
  }
  return { view, tile };
};

/** The middle, on screen, of the tile under the screen's `z`. */
export const middleAt = (place: Place, z: Point): Point => {
  let { view } = place;
  for (let i = 0; i < 64; i++) {
    const k = beyond(apply(view, z));
    if (k < 0) break;
    view = after(TURN_ISOMETRIES[k]!, view);
  }
  return apply(inverse(view), [0, 0]);
};

/** `Place` for the shader. */
export const View = d.struct({
  a: d.vec2f,
  b: d.vec2f,
  x: d.vec3u,
  y: d.vec3u,
  t: d.vec3u,
});
export const viewOf = ({ view, tile }: Place): d.InferInput<typeof View> => ({
  a: d.vec2f(...view.a),
  b: d.vec2f(...view.b),
  x: d.vec3u(...tile[0]),
  y: d.vec3u(...tile[1]),
  t: d.vec3u(...tile[2]),
});

const ROWS = tgpu.const(
  d.arrayOf(d.vec3u, SIDES * 3),
  TURNS.flatMap((turn) => turn.map((row) => d.vec3u(...row))),
);

const multiply = (p: d.v2f, q: d.v2f) => {
  'use gpu';
  return d.vec2f(p.x * q.x - p.y * q.y, p.x * q.y + p.y * q.x);
};
const divide = (p: d.v2f, q: d.v2f) => {
  'use gpu';
  return multiply(p, d.vec2f(q.x, -q.y)) / std.dot(q, q);
};

/** `z` seen from `c`: the translation that takes `c` to the middle, without a turn. */
export const seenFrom = (z: d.v2f, c: d.v2f) => {
  'use gpu';
  const under = multiply(d.vec2f(c.x, -c.y), z);
  return divide(z - c, d.vec2f(1 - under.x, -under.y));
};

/** A point of the disk on the hyperboloid, where distances are arcosh(t t' - x·x'). */
export const lifted = (z: d.v2f) => {
  'use gpu';
  const size = std.dot(z, z);
  return d.vec3f(z * 2, 1 + size) / std.max(1 - size, 1e-6);
};
export const apart = (p: d.v3f, q: d.v3f) => {
  'use gpu';
  const c = std.max(p.z * q.z - std.dot(p.xy, q.xy), 1);
  return std.log(c + std.sqrt(c * c - 1));
};

/** The tile a pixel is in. */
export const Tile = d.struct({
  /** Its middle on the screen's disk. */
  middle: d.vec2f,
  /** Hyperbolic distance to its edge, negative inside. */
  edge: d.f32,
  /** Whose tile it is: the same for one tile wherever it is dragged. */
  member: d.vec3u,
});

/** Folds the disk's point `z` into the middle octagon, and says which tile it came from. */
export const fold = (view: d.InferGPU<typeof View>, z: d.v2f) => {
  'use gpu';
  let a = d.vec2f(view.a);
  let b = d.vec2f(view.b);
  let p = divide(multiply(a, z) + b, multiply(d.vec2f(b.x, -b.y), z) + d.vec2f(a.x, -a.y));
  const size = 1 / Math.sqrt(1 - NEIGHBOUR * NEIGHBOUR);
  let path = d.u32(0);
  let steps = d.u32(0);
  let edge = d.f32(0);
  for (let i = d.u32(0); i <= MOST; i++) {
    const k = std.round((std.atan2(p.y, p.x) * SIDES) / (2 * Math.PI));
    const angle = (k * 2 * Math.PI) / SIDES;
    const u = d.vec2f(std.cos(angle), std.sin(angle));
    const far = std.dot(p, p);
    // sinh of the distance past the edge
    edge = (2 * std.dot(p, u) * COSH_IN - (1 + far) * SINH_IN) / std.max(1 - far, 1e-6);
    if (edge <= 0 || i === MOST) break;
    const c = u * NEIGHBOUR;
    const under = multiply(d.vec2f(c.x, -c.y), p);
    p = divide(c - p, d.vec2f(1 - under.x, -under.y));
    // The half-turn's a is -i and its b is i c, both times `size`
    const turnedA = d.vec2f(a.y, -a.x) + multiply(d.vec2f(-c.y, c.x), d.vec2f(b.x, -b.y));
    const turnedB = d.vec2f(b.y, -b.x) + multiply(d.vec2f(-c.y, c.x), d.vec2f(a.x, -a.y));
    a = turnedA * size;
    b = turnedB * size;
    path = path | ((d.u32(k + SIDES) % SIDES) << (3 * steps));
    steps += 1;
  }
  // The turns back, last first, carry the middle of the first tile to this one's
  let member = d.vec3u(0, 0, 1);
  for (let i = steps; i > 0; i--) {
    const row = ((path >>> (3 * (i - 1))) & 7) * 3;
    member = d.vec3u(
      std.dot(ROWS.$[row], member) % PRIME,
      std.dot(ROWS.$[row + 1], member) % PRIME,
      std.dot(ROWS.$[row + 2], member) % PRIME,
    );
  }
  return Tile({
    middle: divide(b * -1, a),
    edge: std.log(edge + std.sqrt(edge * edge + 1)),
    member: d.vec3u(
      std.dot(view.x, member) % PRIME,
      std.dot(view.y, member) % PRIME,
      std.dot(view.t, member) % PRIME,
    ),
  });
};
