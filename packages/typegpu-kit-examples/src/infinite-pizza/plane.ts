// Moves and mirrors of the Poincaré disk on the CPU. The tiling is Coxeter's: three mirrors that
// meet at 45° enclose one triangle, and their reflections make every other, eight to a corner

/** A point of the disk, as a complex number. */
export type Point = readonly [x: number, y: number];

/** `z → (az + b) / (b̄z + ā)`, after conjugating `z` when `flip` is set. */
export interface Isometry {
  readonly a: Point;
  readonly b: Point;
  readonly flip: boolean;
}

/** Which slice: a product of mirrors, as three columns of whole numbers modulo `PRIME`. */
export type Word = readonly [Column, Column, Column];
type Column = readonly [number, number, number];

/**
 * The mirrors' matrices hold only 1, -1 and √2. Modulo a prime that has a square root of 2, they
 * are whole numbers, so a slice keeps its identity however far the pizza is dragged.
 */
export const PRIME = 65521;
export const ROOT2 = 362;

/** The circle whose arc is the triangle's far side. The other two sides run from the origin. */
const FAR = 2 ** 0.25;
export const CIRCLE: Point = [FAR * Math.cos(Math.PI / 8), FAR * Math.sin(Math.PI / 8)];
export const RADIUS = Math.sqrt(Math.SQRT2 - 1);
/** The far corners' distance from the origin. */
export const CORNER = Math.tanh(Math.acosh(1 + Math.SQRT2) / 2);

const mul = (p: Point, q: Point): Point => [p[0] * q[0] - p[1] * q[1], p[0] * q[1] + p[1] * q[0]];
const conj = (p: Point): Point => [p[0], -p[1]];
const add = (p: Point, q: Point): Point => [p[0] + q[0], p[1] + q[1]];
const divide = (p: Point, q: Point): Point => {
  const size = q[0] * q[0] + q[1] * q[1];
  const [x, y] = mul(p, conj(q));
  return [x / size, y / size];
};

export const identity: Isometry = { a: [1, 0], b: [0, 0], flip: false };
export const home: Word = [
  [1, 0, 0],
  [0, 1, 0],
  [0, 0, 1],
];

export const apply = ({ a, b, flip }: Isometry, point: Point): Point => {
  const z = flip ? conj(point) : point;
  return divide(add(mul(a, z), b), add(mul(conj(b), z), conj(a)));
};

/** `outer` after `inner`, scaled back to determinant 1 so that rounding never builds up. */
export const compose = (outer: Isometry, inner: Isometry): Isometry => {
  const a = outer.flip ? conj(inner.a) : inner.a;
  const b = outer.flip ? conj(inner.b) : inner.b;
  const p = add(mul(outer.a, a), mul(outer.b, conj(b)));
  const q = add(mul(outer.a, b), mul(outer.b, conj(a)));
  const scale = 1 / Math.sqrt(Math.max(p[0] ** 2 + p[1] ** 2 - q[0] ** 2 - q[1] ** 2, 1e-9));
  return {
    a: [p[0] * scale, p[1] * scale],
    b: [q[0] * scale, q[1] * scale],
    flip: outer.flip !== inner.flip,
  };
};

export const invert = ({ a, b, flip }: Isometry): Isometry =>
  flip ? { a, b: [-b[0], b[1]], flip } : { a: conj(a), b: [-b[0], -b[1]], flip };

/** Moves the origin to `p`, straight. */
const shift = (p: Point): Isometry => {
  const scale = 1 / Math.sqrt(1 - p[0] ** 2 - p[1] ** 2);
  return { a: [scale, 0], b: [p[0] * scale, p[1] * scale], flip: false };
};

/** Moves `from` to `to` without turning the plane there. */
export const carry = (from: Point, to: Point): Isometry =>
  compose(shift(to), shift([-from[0], -from[1]]));

const MIRRORS: readonly Isometry[] = [
  { a: [1, 0], b: [0, 0], flip: true },
  { a: [Math.SQRT1_2, Math.SQRT1_2], b: [0, 0], flip: true },
  { a: [-CIRCLE[1] / RADIUS, CIRCLE[0] / RADIUS], b: [0, -1 / RADIUS], flip: true },
];

/** `word` followed by mirror `i`: its column changes sign, and the others gain √2 of it. */
const extend = (word: Word, i: number): Word => {
  const by = word[i]!;
  return word.map((column, j) =>
    column.map((n, k) => (j === i ? (PRIME - n) % PRIME : (n + ROOT2 * by[k]!) % PRIME)),
  ) as unknown as Word;
};

/** The mirror `p` is on the wrong side of, or -1 inside the triangle. */
const wrongSide = ([x, y]: Point): number => {
  if (y < -1e-9) return 0;
  if (y > x + 1e-9) return 1;
  return Math.hypot(x - CIRCLE[0], y - CIRCLE[1]) < RADIUS - 1e-9 ? 2 : -1;
};

/** Folds `map(at)` into the triangle, and returns the map and word that take it there. */
export const fold = (map: Isometry, word: Word, at: Point) => {
  for (let i = 0; i < 80; i++) {
    const side = wrongSide(apply(map, at));
    if (side < 0) break;
    map = compose(MIRRORS[side]!, map);
    word = extend(word, side);
  }
  return { map, word };
};
