import { randf } from '@typegpu/noise';
import { d, std, tgpu } from 'typegpu';

/** Metres across a house, from one row of houses to the next, and from its front to its back. */
export const WIDE = 7;
export const ROW = 30;
export const DEEP = 10.5;
/** Metres from the eye to the fronts of the first row. */
export const FRONT = 25;
export const STOREY = 3.15;
/** Highest ridge in town, chimneys and trees included. */
export const HIGHEST = 21;

const PAINTS = [
  d.vec3f(0.78, 0.3, 0.2),
  d.vec3f(0.86, 0.62, 0.3),
  d.vec3f(0.8, 0.72, 0.58),
  d.vec3f(0.3, 0.5, 0.5),
  d.vec3f(0.84, 0.47, 0.42),
  d.vec3f(0.44, 0.56, 0.68),
  d.vec3f(0.85, 0.79, 0.7),
  d.vec3f(0.56, 0.62, 0.42),
];

export const House = d.struct({
  /** Top of the walls, and how far the ridge stands above them. */
  walls: d.f32,
  rise: d.f32,
  /** 1 where the gable faces the street. */
  gabled: d.f32,
  /** 1 where trees stand in place of a house, and -1 on the near side of the street, kept clear. */
  green: d.f32,
  paint: d.vec3f,
  seed: d.f32,
  chimney: d.f32,
});

/** A span's start where nothing is met. */
export const NOWHERE = 1e6;

export const Span = d.struct({ near: d.f32, far: d.f32, normal: d.vec3f });

/** Narrows a span of a ray to the inside of the plane where `dot(normal, p)` is `reach`. */
const cut = (
  span: d.InferGPU<typeof Span>,
  from: d.v3f,
  along: d.v3f,
  normal: d.v3f,
  reach: number,
) => {
  'use gpu';
  const slope = std.dot(normal, along);
  const gap = reach - std.dot(normal, from);
  const t = gap / std.select(slope, d.f32(1e-6), std.abs(slope) < 1e-6);
  const enters = slope < 0 && t > span.near;
  return Span({
    near: std.select(span.near, t, enters),
    far: std.select(span.far, std.min(span.far, t), slope > 0),
    normal: std.select(span.normal, normal, enters),
  });
};

/** Where a ray crosses the box from `low` to `high`. */
const box = (from: d.v3f, along: d.v3f, low: d.v3f, high: d.v3f) => {
  'use gpu';
  const inverse = d.vec3f(1) / (along + d.vec3f(1e-7));
  const a = (low - from) * inverse;
  const b = (high - from) * inverse;
  const enter = std.min(a, b);
  const leave = std.max(a, b);
  const near = std.max(enter.x, enter.y, enter.z);
  const picked = std.step(d.vec3f(near), enter);
  return Span({
    near,
    far: std.min(leave.x, leave.y, leave.z),
    normal: -std.sign(along) * picked,
  });
};

/** The house, or trees, in a cell: so many houses along the street, so many streets away. */
export const houseOf = (cell: d.v2f) => {
  'use gpu';
  randf.seed2(cell * 1.37 + d.vec2f(3.1, 7.7));
  randf.sample();
  const a = randf.sample();
  const b = randf.sample();
  const c = randf.sample();
  const e = randf.sample();
  const f = randf.sample();
  // Whole blocks are parks here and there
  randf.seed2(std.floor(d.vec2f(cell.x + cell.y * 3.7, cell.y) / d.vec2f(11, 4)) + 17.3);
  randf.sample();
  const park = std.step(0.86, randf.sample()) * std.step(cell.y, -2);
  const tree =
    std.max(std.step(0.93, e), park * std.step(0.12, e)) *
    std.step(0.5, std.abs(cell.y) + std.step(4, std.abs(cell.x)));
  const pick = d.u32(b * PAINTS.length);
  let paint = d.vec3f();
  for (const k of tgpu.unroll(std.range(PAINTS.length))) {
    paint += PAINTS[k]! * std.select(d.f32(0), d.f32(1), pick === k);
  }
  return House({
    walls: STOREY * (2 + std.floor(a * 2.6)) + 0.9,
    rise: 2.6 + f * 1.8,
    gabled: std.step(0.55, c),
    green: std.select(tree, d.f32(-1), cell.y > 0),
    paint,
    seed: f,
    chimney: a * 7 - std.floor(a * 7),
  });
};

/** Where a ray in a house's own space, its front at z = 0, meets the house. */
export const meet = (house: d.InferGPU<typeof House>, from: d.v3f, along: d.v3f) => {
  'use gpu';
  const top = house.walls + house.rise;
  let span = box(from, along, d.vec3f(0, -0.5, -DEEP), d.vec3f(WIDE, top, 0));
  if (house.gabled > 0.5) {
    const slope = std.normalize(d.vec2f(house.rise, WIDE / 2));
    span = cut(
      span,
      from,
      along,
      d.vec3f(slope.x, slope.y, 0),
      slope.x * (WIDE / 2) + slope.y * top,
    );
    span = cut(
      span,
      from,
      along,
      d.vec3f(-slope.x, slope.y, 0),
      -slope.x * (WIDE / 2) + slope.y * top,
    );
  } else {
    const slope = std.normalize(d.vec2f(house.rise, DEEP / 2));
    span = cut(
      span,
      from,
      along,
      d.vec3f(0, slope.y, slope.x),
      slope.x * (-DEEP / 2) + slope.y * top,
    );
    span = cut(
      span,
      from,
      along,
      d.vec3f(0, slope.y, -slope.x),
      slope.x * (DEEP / 2) + slope.y * top,
    );
  }
  return span;
};

/** The chimney, whose span is empty where it stands behind the house. */
export const stack = (house: d.InferGPU<typeof House>, from: d.v3f, along: d.v3f) => {
  'use gpu';
  const x = 0.7 + house.chimney * (WIDE - 2.6);
  const top = house.walls + house.rise;
  return box(
    from,
    along,
    d.vec3f(x, house.walls, -DEEP * 0.5 - 1.6),
    d.vec3f(x + 1.1, top + 1.25, -DEEP * 0.5 - 0.6),
  );
};

/** A clump of three round trees. */
export const grove = (house: d.InferGPU<typeof House>, from: d.v3f, along: d.v3f) => {
  'use gpu';
  let best = Span({ near: NOWHERE, far: -1, normal: d.vec3f(0, 1, 0) });
  for (const k of tgpu.unroll(std.range(3))) {
    const middle = d.vec3f(
      1.6 + k * 1.9,
      4.4 + 1.5 * std.fract(house.seed * 7 + k * 0.37),
      -3.2 - 2.4 * std.fract(house.seed * 3 + k * 0.61),
    );
    const radius = 2.1 + 0.7 * std.fract(house.seed * 5 + k * 0.71);
    const away = from - middle;
    const b = std.dot(away, along);
    const disc = b * b - std.dot(away, away) + radius * radius;
    const t = -b - std.sqrt(std.max(disc, 0));
    if (disc > 0 && t > 0 && t < best.near) {
      best = Span({ near: t, far: t + 1, normal: (away + along * t) / radius });
    }
  }
  return best;
};
