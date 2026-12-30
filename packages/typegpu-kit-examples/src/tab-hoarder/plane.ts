// The hyperbolic plane in the Poincaré disk, and its {4,8} tiling by oblong pages, on the CPU.
// After Coxeter's tessellations and Escher's Circle Limit prints: eight right angles' worth of
// corners meet at every vertex, so a page slid all the way round one comes back the right way up,
// and every page in the plane agrees on which way is up.
//
// A page is `HALF_X` by `HALF_Y` from its middle to its edges, with sinh(HALF_X) = 1 and
// sinh²(HALF_Y) = 1/2, whose product cos 45° makes eight corners fit. With x and y measured in
// units of the step's sinh, the steps from page to page are whole-number matrices:
//   right: x' = 3x + t, t' = 8x + 3t      up: y' = 2y + t, t' = 3y + 2t
// so a page's address, the image of the origin, is exact in 32 bits however far you travel.

/** Hyperbolic distances from a page's middle to its side and its top. */
export const HALF_X = Math.asinh(1);
export const HALF_Y = Math.asinh(Math.SQRT1_2);
/** The same edges in the Klein disk, where geodesics are straight and a page is a rectangle. */
export const KLEIN_X = Math.tanh(HALF_X);
export const KLEIN_Y = Math.tanh(HALF_Y);

/** A point of the disk as a complex number. */
export type Point = readonly [x: number, y: number];

/** An isometry z → (az + b) / (b̄z + ā), as the real and imaginary parts of a and b. */
export type Move = readonly [ax: number, ay: number, bx: number, by: number];

export const STILL: Move = [1, 0, 0, 0];

/** `first`, then `then`. */
export function after(then: Move, first: Move): Move {
  const [ax, ay, bx, by] = then;
  const [cx, cy, ex, ey] = first;
  const x = ax * cx - ay * cy + bx * ex + by * ey;
  const y = ax * cy + ay * cx + by * ex - bx * ey;
  const u = ax * ex - ay * ey + bx * cx + by * cy;
  const v = ax * ey + ay * ex + by * cx - bx * cy;
  // Rounding drifts off |a|² - |b|² = 1, so every product returns to it
  const size = Math.sqrt(Math.max(x * x + y * y - u * u - v * v, 1e-12));
  return [x / size, y / size, u / size, v / size];
}

export const inverse = ([ax, ay, bx, by]: Move): Move => [ax, -ay, -bx, -by];

export function apply([ax, ay, bx, by]: Move, [x, y]: Point): Point {
  const nx = ax * x - ay * y + bx;
  const ny = ax * y + ay * x + by;
  const dx = bx * x + by * y + ax;
  const dy = bx * y - by * x - ay;
  const size = dx * dx + dy * dy;
  return [(nx * dx + ny * dy) / size, (ny * dx - nx * dy) / size];
}

/** The translation that takes the middle of the disk to `point`. */
export function toward([x, y]: Point): Move {
  const size = 1 / Math.sqrt(Math.max(1 - x * x - y * y, 1e-12));
  return [size, 0, x * size, y * size];
}

export const turn = (angle: number): Move => [Math.cos(angle / 2), Math.sin(angle / 2), 0, 0];

/** The translation along the geodesic through both points that takes `from` to `to`. */
export function carry(from: Point, to: Point, share = 1): Move {
  const home = toward(from);
  const [x, y] = apply(inverse(home), to);
  const size = Math.hypot(x, y);
  if (size < 1e-9) return STILL;
  const reach = Math.tanh(Math.atanh(Math.min(size, 1 - 1e-9)) * share) / size;
  return after(home, after(toward([x * reach, y * reach]), inverse(home)));
}

/** Hyperbolic distance of `point` from the middle of the disk. */
export const depth = ([x, y]: Point) => 2 * Math.atanh(Math.min(Math.hypot(x, y), 1 - 1e-12));

/** Steps to the page on the right, left, top and bottom. */
export const STEPS: readonly Move[] = [
  toward([Math.tanh(HALF_X), 0]),
  toward([-Math.tanh(HALF_X), 0]),
  toward([0, Math.tanh(HALF_Y)]),
  toward([0, -Math.tanh(HALF_Y)]),
];

/** The exact matrix of a page by columns x, y and t, in wrapping 32-bit integers. */
export type Address = Int32Array;
export const origin = (): Address => Int32Array.of(1, 0, 0, 0, 1, 0, 0, 0, 1);

/** The address one step on from `from`. The shader's fold does the same, step for step. */
export function step(from: Address, way: number): Address {
  const next = from.slice();
  const [column, cosh, square] = way < 2 ? [0, 3, 8] : [3, 2, 3];
  const sign = way % 2 === 0 ? 1 : -1;
  for (let i = 0; i < 3; i++) {
    const side = from[column + i]!;
    const time = from[6 + i]!;
    next[column + i] = Math.imul(cosh, side) + Math.imul(sign * square, time);
    next[6 + i] = Math.imul(sign, side) + Math.imul(cosh, time);
  }
  return next;
}

/** The step that brings `point` nearer the middle page, or -1 inside it. */
export function wayOut([x, y]: Point): number {
  const klein = 2 / (1 + x * x + y * y);
  const over = Math.abs(x * klein) / KLEIN_X;
  const up = Math.abs(y * klein) / KLEIN_Y;
  if (Math.max(over, up) <= 1 + 1e-9) return -1;
  return over > up ? (x > 0 ? 0 : 1) : y > 0 ? 2 : 3;
}

/** Cells of the table that says what each page shows. */
export const CELLS = 4096;

/** A page's cell. The same mix as the shader's `cellAt`, bit for bit, so both agree on a page. */
export function cellOf(address: Address): number {
  let h = (Math.imul(address[6]!, 0x1e3779b1) + Math.imul(address[7]!, 0x35ebca77)) >>> 0;
  h = Math.imul(h ^ (h >>> 15), 0x2c1b3c6d) >>> 0;
  return h >>> 20;
}
