// The hyperbolic plane in the Poincaré disk, and its tiling by right-angled hexagons. On the CPU
// an isometry is an element of SU(1,1); the shader folds a point into one hexagon by reflecting it
// in the hexagon's sides, after Coxeter's reflection groups

import { d, std } from 'typegpu';

/** The sides' circles: centres √2 from the middle, radius 1, so each meets the rim at 90°. */
const CENTRE = Math.SQRT2;
/** Distance in the disk from the middle to the middle of a side. */
export const MIDDLE = Math.SQRT2 - 1;
/** Distance in the disk from the middle to a corner, where two lanes cross. */
export const CORNER = 1 / Math.sqrt(3);
/** Hyperbolic length of a side of the {6,4} hexagon. */
export const SIDE = 2 * Math.acosh(Math.cos(Math.PI / 6) / Math.sin(Math.PI / 4));
const SIXTH = Math.PI / 3;
/** The most reflections a pixel takes. The rim's last pixel needs about nine. */
const FOLDS = 14;

export type Complex = readonly [x: number, y: number];

/** The isometry z → (a z + b) / (b̄ z + ā), with |a|² − |b|² = 1. */
export interface Move {
  readonly a: Complex;
  readonly b: Complex;
}

export const STILL: Move = { a: [1, 0], b: [0, 0] };

const times = ([ax, ay]: Complex, [bx, by]: Complex): Complex => [
  ax * bx - ay * by,
  ax * by + ay * bx,
];
const conj = ([x, y]: Complex): Complex => [x, -y];
const plus = (a: Complex, b: Complex): Complex => [a[0] + b[0], a[1] + b[1]];

/** `first`, then `next`, normalized so that long chains stay isometries. */
export function chain(first: Move, next: Move): Move {
  const a = plus(times(next.a, first.a), times(next.b, conj(first.b)));
  const b = plus(times(next.a, first.b), times(next.b, conj(first.a)));
  const size = 1 / Math.sqrt(a[0] ** 2 + a[1] ** 2 - b[0] ** 2 - b[1] ** 2);
  return { a: [a[0] * size, a[1] * size], b: [b[0] * size, b[1] * size] };
}

export const inverse = ({ a, b }: Move): Move => ({ a: conj(a), b: [-b[0], -b[1]] });

export const apply = ({ a, b }: Move, z: Complex): Complex => {
  const top = plus(times(a, z), b);
  const under = plus(times(conj(b), z), conj(a));
  const size = under[0] ** 2 + under[1] ** 2;
  const [x, y] = times(top, conj(under));
  return [x / size, y / size];
};

/** Slides the middle of the disk to `to`. */
export const slide = (to: Complex): Move => {
  const a = 1 / Math.sqrt(1 - to[0] ** 2 - to[1] ** 2);
  return { a: [a, 0], b: [to[0] * a, to[1] * a] };
};

/** Slides `distance` along the real axis. */
export const ahead = (distance: number) => slide([Math.tanh(distance / 2), 0]);

export const turn = (angle: number): Move => ({
  a: [Math.cos(angle / 2), Math.sin(angle / 2)],
  b: [0, 0],
});

/** The translation along the geodesic from `from` to `to`. */
export function carry(from: Complex, to: Complex): Move {
  const home = slide([-from[0], -from[1]]);
  return chain(chain(home, slide(apply(home, to))), slide(from));
}

/** Hyperbolic distance from the middle of the disk. */
export const reach = ([x, y]: Complex) => 2 * Math.atanh(Math.min(Math.hypot(x, y), 0.999999));

export const apart = (a: Complex, b: Complex) => reach(apply(slide([-a[0], -a[1]]), b));

/**
 * Where a point of the tiling lies: `move`, then a mirror image when `sides` has an odd number of
 * bits, takes the disk to the hexagon. Bit k of `sides` counts the reflections in side k, modulo 2.
 * Every relation of the group keeps it, so all paths to a tile agree.
 */
export interface Tile {
  readonly move: Move;
  readonly sides: number;
}

export const bit = (sides: number, k: number) => (sides >> (((k % 6) + 6) % 6)) & 1;

export const mirrored = (sides: number) => {
  let odd = 0;
  for (let k = 0; k < 6; k++) odd ^= bit(sides, k);
  return odd === 1;
};

export const place = ({ move, sides }: Tile, z: Complex): Complex => {
  const w = apply(move, z);
  return mirrored(sides) ? conj(w) : w;
};

/** Reflects a tile's frame until the point `z` of the disk lies in the hexagon. */
export function settle(tile: Tile, z: Complex): Tile {
  let now = tile;
  for (let i = 0; i < 64; i++) {
    const [x, y] = place(now, z);
    const side = (Math.round(Math.atan2(y, x) / SIXTH) + 6) % 6;
    const c: Complex = [CENTRE * Math.cos(side * SIXTH), CENTRE * Math.sin(side * SIXTH)];
    if ((x - c[0]) ** 2 + (y - c[1]) ** 2 >= 1 - 1e-9) break;
    // The reflection is w → N(w̄), with N in SU(1,1)
    const flip: Move = { a: times([0, 1], c), b: [0, -1] };
    const next = mirrored(now.sides) ? flip : { a: conj(flip.a), b: conj(flip.b) };
    now = { move: chain(now.move, next), sides: now.sides ^ (1 << side) };
  }
  return now;
}

/** The side of a settled tile nearest the middle of the disk. */
export function nearestSide(tile: Tile) {
  const [x, y] = place(tile, [0, 0]);
  return (Math.round(Math.atan2(y, x) / SIXTH) + 6) % 6;
}

/** Which way a lane runs through a tile: crossing either neighbouring side turns it round. */
const heading = (sides: number, side: number) =>
  bit(sides, side - 1) === bit(sides, side + 1) ? 1 : -1;

/** The angle on the disk, at its middle, of what a move turns to the right. */
export const bearing = ({ a }: Move) => -2 * Math.atan2(a[1], a[0]);

/** Takes the disk to the lane of a tile's side: it runs along the real axis, to the right. */
export function lane(tile: Tile, side: number): Move {
  const odd = mirrored(tile.sides);
  const spin = turn((odd ? 1 : -1) * side * SIXTH);
  const centred = chain(chain(tile.move, spin), slide([-MIDDLE, 0]));
  const along = odd ? Math.PI / 2 : -Math.PI / 2;
  return chain(centred, turn(along + (heading(tile.sides, side) < 0 ? Math.PI : 0)));
}

export const mul = (a: d.v2f, b: d.v2f) => {
  'use gpu';
  return d.vec2f(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
};

/** Applies a `Move` packed as `a`, `b`. */
export const moved = (move: d.v4f, z: d.v2f) => {
  'use gpu';
  const top = mul(move.xy, z) + move.zw;
  const under = mul(d.vec2f(move.z, -move.w), z) + d.vec2f(move.x, -move.y);
  return mul(top, d.vec2f(under.x, -under.y)) / std.dot(under, under);
};

/** Turns a direction at `z` as a packed `Move` turns it. */
export const turned = (move: d.v4f, z: d.v2f, direction: d.v2f) => {
  'use gpu';
  const under = mul(d.vec2f(move.z, -move.w), z) + d.vec2f(move.x, -move.y);
  const back = std.normalize(d.vec2f(under.x, -under.y));
  return mul(mul(back, back), direction);
};

/** Distances along the real axis and out from it. */
export const strip = (u: d.v2f) => {
  'use gpu';
  const size = std.dot(u, u);
  return d.vec2f(
    std.atanh(std.clamp((2 * u.x) / (1 + size), -0.99999, 0.99999)),
    std.asinh((2 * u.y) / std.max(1 - size, 1e-5)),
  );
};

export const Folded = d.struct({
  at: d.vec2f,
  /** The direction handed in, turned with the point. */
  light: d.vec2f,
  sides: d.u32,
});

/** Folds a point of a tile's frame into the hexagon, with the direction `light` at it. */
export const fold = (point: d.v2f, direction: d.v2f, start: number) => {
  'use gpu';
  let at = d.vec2f(point);
  let light = d.vec2f(direction);
  let sides = d.u32(start);
  for (let i = 0; i < FOLDS; i++) {
    const side = d.i32(std.round(std.atan2(at.y, at.x) / SIXTH) + 6) % 6;
    const angle = d.f32(side) * SIXTH;
    const from = at - d.vec2f(std.cos(angle), std.sin(angle)) * CENTRE;
    const size = std.dot(from, from);
    if (size >= 1) break;
    light = light - from * ((2 * std.dot(from, light)) / size);
    at = at - from + from / size;
    sides = sides ^ (d.u32(1) << d.u32(side));
  }
  return Folded({ at, light, sides });
};

export const sideBit = (sides: number, k: number) => {
  'use gpu';
  return (sides >>> d.u32((k + 12) % 6)) & 1;
};

export const Lane = d.struct({
  /** Distances along the lane, forward, and to its left. */
  at: d.vec2f,
  light: d.vec2f,
  /** Same for all of a lane's fish, and different on the lanes around it: 0 to 47. */
  name: d.u32,
});

/** The lane along side `side`, as a point folded into the hexagon sees it. */
export const laneAt = (folded: d.InferGPU<typeof Folded>, side: number) => {
  'use gpu';
  const angle = d.f32(side) * SIXTH;
  const spin = d.vec2f(std.cos(angle), -std.sin(angle));
  const w = mul(spin, folded.at);
  const under = d.vec2f(1 - MIDDLE * w.x, MIDDLE * w.y);
  const size = std.dot(under, under);
  const u = mul(w - d.vec2f(MIDDLE, 0), under) / size;
  const light = mul(mul(under, under) / size, mul(spin, folded.light));
  const odd = std.countOneBits(folded.sides) & 1;
  const forward = std.select(
    d.f32(-1),
    d.f32(1),
    sideBit(folded.sides, side - 1) === sideBit(folded.sides, side + 1),
  );
  const facing = d.vec2f(forward, forward * (1 - 2 * d.f32(odd)));
  const name =
    d.u32(side) * 8 +
    sideBit(folded.sides, side + 2) * 4 +
    sideBit(folded.sides, side + 3) * 2 +
    sideBit(folded.sides, side + 4);
  return Lane({
    at: strip(d.vec2f(u.y, -u.x)) * facing,
    light: d.vec2f(light.y, -light.x) * facing,
    name,
  });
};
