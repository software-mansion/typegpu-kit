// The hyperbolic plane on the CPU: points on the hyperboloid, the flat's right-angled hexagon
// rooms, and a name for every room that stays exact however far the robot drives

/** A point or direction (x, y, t). Points satisfy x² + y² - t² = -1; the disk shows them at xy / (1 + t). */
export type Vec = readonly [number, number, number];
/** An isometry, as the images of the x, y and t axes. */
export type Frame = readonly [Vec, Vec, Vec];
/** A room: where its own coordinates land in the view, and its name in the group. */
export interface Room {
  frame: Frame;
  name: Name;
}
/** A room's name: six wrapping 32-bit integers. */
export type Name = readonly number[];

/** Sides of a room. Four rooms meet at every corner, so the tiling is {6, 4}. */
export const SIDES = 6;
export const ORIGIN: Vec = [0, 0, 1];
const IDENTITY: Frame = [[1, 0, 0], [0, 1, 0], ORIGIN];

/** From a room's centre to the middle of a wall: cosh r = cos(π/4) / sin(π/6). */
export const WALL = Math.acosh(Math.SQRT2);
/** Angle of the middle of side `i`. */
export const sideAngle = (i: number) => Math.PI / 2 + (i * Math.PI) / 3;
/** The walls' unit normals, each the mirror that swaps a room with its neighbour. */
export const NORMALS: readonly Vec[] = Array.from({ length: SIDES }, (_, i) => [
  Math.cosh(WALL) * Math.cos(sideAngle(i)),
  Math.cosh(WALL) * Math.sin(sideAngle(i)),
  Math.sinh(WALL),
]);

export const dot = (a: Vec, b: Vec) => a[0] * b[0] + a[1] * b[1] - a[2] * b[2];
const plus = (a: Vec, b: Vec, k = 1): Vec => [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k];
const times = (a: Vec, k: number): Vec => [a[0] * k, a[1] * k, a[2] * k];

/** Puts a drifting point back on the hyperboloid. */
export const settle = (p: Vec): Vec => [p[0], p[1], Math.sqrt(1 + p[0] * p[0] + p[1] * p[1])];
export const distance = (a: Vec, b: Vec) => Math.acosh(Math.max(1, -dot(a, b)));

/** The point `r` away from the centre at `angle`. */
export const polar = (r: number, angle: number): Vec => [
  Math.sinh(r) * Math.cos(angle),
  Math.sinh(r) * Math.sin(angle),
  Math.cosh(r),
];
/** The point the disk shows at x, y. */
export const fromDisk = (x: number, y: number): Vec => {
  const s = 1 - x * x - y * y;
  return [(2 * x) / s, (2 * y) / s, (2 - s) / s];
};

export const apply = (m: Frame, p: Vec): Vec =>
  plus(plus(times(m[0], p[0]), m[1], p[1]), m[2], p[2]);
export const compose = (a: Frame, b: Frame): Frame => [
  apply(a, b[0]),
  apply(a, b[1]),
  apply(a, b[2]),
];
/** An isometry's inverse is its transpose with the signs of time flipped. */
export const invert = ([x, y, t]: Frame): Frame => [
  [x[0], y[0], -t[0]],
  [x[1], y[1], -t[1]],
  [-x[2], -y[2], t[2]],
];
/** Removes rounding drift with Gram-Schmidt under the hyperbolic dot product. */
export const straighten = (m: Frame): Frame => {
  const t = settle(m[2]);
  let x = plus(m[0], t, dot(m[0], t));
  x = times(x, 1 / Math.sqrt(dot(x, x)));
  let y = plus(plus(m[1], t, dot(m[1], t)), x, -dot(m[1], x));
  y = times(y, 1 / Math.sqrt(dot(y, y)));
  return [x, y, t];
};

/** The point a share `f` of the way along the geodesic from `a` to `b`. */
export const between = (a: Vec, b: Vec, f: number): Vec => {
  const d = distance(a, b);
  if (d < 1e-6) return b;
  return settle(
    plus(times(a, Math.sinh((1 - f) * d) / Math.sinh(d)), b, Math.sinh(f * d) / Math.sinh(d)),
  );
};

/** The translation along the line from the view's middle through `p` that brings `p` nearer by `by`. */
export const pull = (p: Vec, by: number): Frame =>
  carry(ORIGIN, polar(by, Math.atan2(-p[1], -p[0])));

/** Half a turn about `c`. */
const halfTurn = (c: Vec): Frame => {
  const turned = (p: Vec) => plus(times(p, -1), c, -2 * dot(p, c));
  return [turned(IDENTITY[0]), turned(IDENTITY[1]), turned(IDENTITY[2])];
};
/**
 * The hyperbolic translation along the geodesic from `a` that carries `a` to `b`: two half turns.
 * Its rounding error grows as e^2d with the distance of `a`, so keep `a` in the visible disk.
 */
export const carry = (a: Vec, b: Vec): Frame => compose(halfTurn(between(a, b, 0.5)), halfTurn(a));

/** The mirror in side `i`, in a room's own coordinates. */
const MIRRORS: readonly Frame[] = NORMALS.map((n) => {
  const mirrored = (p: Vec) => plus(p, n, -2 * dot(p, n));
  return [mirrored(IDENTITY[0]), mirrored(IDENTITY[1]), mirrored(IDENTITY[2])];
});

/** `p` in the coordinates of the room beyond side `i`. */
export const mirror = (p: Vec, i: number): Vec => apply(MIRRORS[i]!, p);

/** Weight of the walls that do not touch, in `step`. Any integer from 2 gives a faithful action. */
export const WEIGHT = 3;
/** The first room's name. Any numbers do; these put seven kinds of room round the start. */
const HOME: Name = [0x4f452c81, 0x641bd7ca, 0x78f28313, 0x8dc92e5c, 0xa29fd9a5, 0xb77684ee];

/**
 * The name of the room beyond side `i`. The rooms are the elements of a Coxeter group whose mirrors
 * commute when their walls touch and are free otherwise. This is its action on integer vectors: the
 * same room gets the same name by whichever doors it is reached, with nothing to round.
 */
export const step = (name: Name, i: number): Name => {
  const far = name[(i + 2) % SIDES]! + name[(i + 3) % SIDES]! + name[(i + 4) % SIDES]!;
  return name.map((value, k) => (k === i ? (Math.imul(WEIGHT, far) - value) >>> 0 : value));
};

/** Mixes a name to one 32-bit number. `hashOf` in `flat.ts` is its twin in the shader. */
export const hash = (name: Name) =>
  name.reduce((h, value) => {
    const mixed = Math.imul(h ^ value, 0x9e3779b1) >>> 0;
    return (mixed ^ (mixed >>> 15)) >>> 0;
  }, 0);

export const home = (): Room => ({ frame: IDENTITY, name: HOME });
/** The room beyond side `i`. */
export const neighbour = ({ frame, name }: Room, i: number): Room => ({
  frame: straighten(compose(frame, MIRRORS[i]!)),
  name: step(name, i),
});

/** The sides to cross from `room` to reach the room that holds `p`, at most `most`. */
export const wayTo = (room: Room, p: Vec, most = 24): number[] => {
  const way: number[] = [];
  let at = apply(invert(room.frame), p);
  while (way.length < most) {
    const past = NORMALS.map((n) => dot(at, n));
    const worst = past.indexOf(Math.max(...past));
    if (past[worst]! < 1e-6) break;
    way.push(worst);
    at = apply(MIRRORS[worst]!, at);
  }
  return way;
};
