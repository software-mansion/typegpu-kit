// What stands under each sky: a flat, poster-like skyline per city in a few layers, lit by the same
// sun and air as the sky behind it and hazed towards the horizon. At night its windows light up

import { randf } from '@typegpu/noise';
import { opSmoothUnion, sdBox2d, sdDisk, sdLine } from '@typegpu/sdf';
import { d, std, tgpu } from 'typegpu';

/** The light a skyline is drawn in, already exposed. */
export const Outdoors = d.struct({
  /** From the whole sky, and from the sun on walls that face the window and on roofs. */
  sky: d.vec3f,
  sun: d.vec3f,
  /** The sky at the horizon, which far things fade into. */
  haze: d.vec3f,
  /** 1 at night, when windows light up. */
  night: d.f32,
  /** The units a pixel spans. */
  fine: d.f32,
  seconds: d.f32,
});

export const outdoors = tgpu.privateVar(Outdoors);

/** The colour of something `far`, from 0 to 1, with linear `albedo`. */
const lit = tgpu.fn(
  [d.vec3f, d.f32],
  d.vec3f,
)((albedo, far) => {
  'use gpu';
  return std.mix(albedo * (outdoors.$.sky * 0.5 + outdoors.$.sun), outdoors.$.haze, far);
});

/** Lays `color` over `under` where `distance` is negative. */
const over = (under: d.v3f, color: d.v3f, distance: number) => {
  'use gpu';
  return std.mix(under, color, std.saturate(0.5 - distance / outdoors.$.fine));
};

/** A smooth hill's height at `x`. */
const hill = tgpu.fn(
  [d.f32, d.f32, d.f32, d.f32],
  d.f32,
)((x, middle, width, height) => {
  'use gpu';
  const t = (x - middle) / width;
  return height / (1 + t * t * t * t + t * t * 0.6);
});

/** A ridge line of `octaves` folded waves, for mountains. */
const ridge = (x: number, seed: number, height: number) => {
  'use gpu';
  const a = std.abs(std.fract(x * 0.7 + seed) - 0.5) * 2;
  const b = std.abs(std.fract(x * 1.9 + seed * 3.7) - 0.5) * 2;
  const c = std.abs(std.fract(x * 5.3 + seed * 7.1) - 0.5) * 2;
  return height * (0.25 + a * 0.5 + b * 0.2 + c * 0.07);
};

/** Rows of houses or towers `wide` across, from `low` to `high`, with windows that come on. */
const blocks = tgpu.fn(
  [d.vec3f, d.vec2f, d.vec3f, d.vec4f, d.f32, d.f32],
  d.vec3f,
)((under, p, paint, shape, far, roof) => {
  'use gpu';
  const wide = shape.x;
  const at = p.x / wide + shape.w * 0.37;
  const cell = std.floor(at);
  randf.seed2(d.vec2f(cell, shape.w));
  const tall = std.mix(shape.y, shape.z, randf.sample() ** 2);
  const tone = randf.sample();
  const local = d.vec2f((at - cell - 0.5) * wide, p.y);
  // `roof` above 0 gives every house a gable
  const top = tall + roof * (0.5 - std.abs(local.x) / wide) * wide;
  const wall = std.max(local.y - top, std.abs(local.x) - wide * 0.5);
  let color = lit(paint * (0.72 + tone * 0.5), far);
  const grid = d.vec2f(0.052, 0.066);
  const pane = std.floor(d.vec2f(local.x + 9 * grid.x, local.y) / grid);
  const inside = std.abs(std.fract(d.vec2f(local.x + 9 * grid.x, local.y) / grid) - 0.5);
  randf.seed3(d.vec3f(pane, cell + shape.w * 31));
  const on = std.step(randf.sample(), outdoors.$.night * 0.55);
  const warm = std.mix(d.vec3f(1.1, 0.62, 0.22), d.vec3f(0.95, 0.85, 0.6), randf.sample());
  const glass = std.step(std.max(inside.x * 1.05, inside.y), 0.29) * std.step(0.03, tall - local.y);
  color = std.mix(color, color * 0.62, glass * (1 - far));
  color = std.mix(color, warm * (1 - far * 0.6), glass * on);
  return over(under, color, wall);
});

/** Water from the horizon down, with the sky in it. */
const sea = (under: d.v3f, p: d.v2f, tint: d.v3f) => {
  'use gpu';
  const depth = std.saturate(-p.y * 1.6 + 0.12);
  const ripple = std.sin(p.y * 160 + std.sin(p.x * 9 + outdoors.$.seconds * 0.8) * 2) * 0.05;
  const color = outdoors.$.haze * (0.78 - depth * 0.4 + ripple) + lit(tint, 0) * 0.5;
  return over(under, color, p.y);
};

const palm = (p: d.v2f, foot: d.v2f, tall: number) => {
  'use gpu';
  const top = foot + d.vec2f(0.1, tall);
  let shape = sdLine(p, foot, foot + d.vec2f(0.02, tall * 0.55)) - 0.018;
  shape = std.min(shape, sdLine(p, foot + d.vec2f(0.02, tall * 0.55), top) - 0.014);
  const q = p - top;
  // Fronds, drooping arcs from the crown
  for (let i = 0; i < 5; i++) {
    const way = (d.f32(i) - 2) * 0.15;
    const x = std.clamp(q.x, std.min(0, way), std.max(0, way));
    const fall = std.select(
      std.abs(q.x) * (0.5 - std.abs(way) * 4) + q.x * q.x * 5,
      d.f32(0),
      std.abs(way) < 0.01,
    );
    const leaf = d.vec2f(q.x - x, q.y + fall);
    shape = std.min(shape, std.length(leaf) * 0.7 - 0.02 * (1 - std.abs(x) / 0.3));
  }
  return shape;
};

/**
 * A city's skyline over `under`, the sky at this pixel. `p` is in units from the horizon, and
 * `mark` is where its landmark stands.
 */
export const landAt = (under: d.v3f, p: d.v2f, mark: number, city: number) => {
  'use gpu';
  const q = p - d.vec2f(mark, 0);
  const night = outdoors.$.night;
  let color = d.vec3f(under);
  switch (city) {
    case 0: {
      // A crater over the bay, and palms
      const rim = std.min(hill(q.x, 0.1, 0.62, 0.5), 0.36 + 0.12 * std.saturate(0.5 - q.x));
      color = over(color, lit(d.vec3f(0.16, 0.24, 0.12), 0.35), p.y - rim);
      color = sea(color, p, d.vec3f(0.02, 0.16, 0.2));
      color = blocks(
        color,
        p - d.vec2f(0, -0.1),
        d.vec3f(0.6, 0.52, 0.45),
        d.vec4f(0.15, 0.03, 0.34, 3),
        0.12,
        0,
      );
      color = over(color, lit(d.vec3f(0.45, 0.36, 0.22), 0), p.y + 0.12);
      const trees = std.min(
        palm(q, d.vec2f(-0.32, -0.2), 0.72),
        palm(q, d.vec2f(0.28, -0.2), 0.95),
      );
      color = over(color, lit(d.vec3f(0.04, 0.1, 0.05), 0), trees);
      break;
    }
    case 1: {
      // Towers, one with a stepped crown and a mast
      color = blocks(color, p, d.vec3f(0.34, 0.33, 0.38), d.vec4f(0.2, 0.15, 0.66, 5), 0.45, 0);
      const x = std.abs(q.x);
      let tower = std.max(x - 0.17, p.y - 0.78);
      tower = std.min(tower, std.max(x - 0.125, p.y - 0.94));
      tower = std.min(tower, std.max(x - 0.08, p.y - 1.05));
      tower = std.min(tower, std.max(x - 0.045 * std.saturate((1.4 - p.y) * 3), p.y - 1.4));
      const strip = std.step(0.5, std.fract(q.x * 21)) * std.step(p.y, 0.94);
      let stone = lit(d.vec3f(0.5, 0.43, 0.36) * (1 - strip * 0.3), 0.08);
      const crown = std.smoothstep(0.76, 0.98, p.y) * night;
      stone += d.vec3f(1, 0.72, 0.36) * crown * 0.75;
      randf.seed2(std.floor(d.vec2f(q.x * 21, p.y * 16)));
      stone += d.vec3f(1, 0.7, 0.32) * strip * std.step(randf.sample(), night * 0.55) * 0.8;
      color = over(color, stone, tower);
      color = blocks(color, p, d.vec3f(0.36, 0.2, 0.16), d.vec4f(0.24, 0.1, 0.56, 9), 0.04, 0);
      break;
    }
    case 2: {
      // A sugar loaf in the bay, with its cable car, and a ridge behind
      color = over(
        color,
        lit(d.vec3f(0.1, 0.2, 0.13), 0.5),
        p.y - hill(q.x, -1.5, 0.9, 0.55) - hill(q.x, 1.5, 0.7, 0.35),
      );
      const loaf = std.max(hill(q.x, 0, 0.3, 0.92), hill(q.x, -0.62, 0.34, 0.4));
      const cable = std.abs(
        q.y -
          std.mix(0.4, 0.88, std.saturate((q.x + 0.62) / 0.6)) +
          std.sin(std.saturate((q.x + 0.62) / 0.6) * Math.PI) * 0.03,
      );
      const wire = std.max(cable - 0.006, std.abs(q.x + 0.31) - 0.3);
      color = over(color, lit(d.vec3f(0.05), 0.2), wire);
      const ride = std.fract(outdoors.$.seconds * 0.05);
      const car = d.vec2f(
        -0.62 + 0.55 * ride,
        0.4 + 0.44 * ride - std.sin(ride * Math.PI) * 0.03 - 0.04,
      );
      color = over(
        color,
        lit(d.vec3f(0.9, 0.25, 0.1), 0) + d.vec3f(1, 0.6, 0.2) * night,
        sdBox2d(q - car, d.vec2f(0.035, 0.02)) - 0.01,
      );
      color = over(color, lit(d.vec3f(0.13, 0.17, 0.1), 0.15), p.y - loaf);
      color = sea(color, p, d.vec3f(0.02, 0.14, 0.16));
      color = blocks(
        color,
        p - d.vec2f(0, -0.12),
        d.vec3f(0.75, 0.68, 0.58),
        d.vec4f(0.13, 0.02, 0.3, 4),
        0.05,
        0,
      );
      break;
    }
    case 3: {
      // Hills of tiled roofs, and a red bridge
      color = over(color, lit(d.vec3f(0.2, 0.24, 0.14), 0.5), p.y - hill(q.x, 0.9, 0.8, 0.3));
      color = sea(color, p, d.vec3f(0.03, 0.12, 0.2));
      const red = lit(d.vec3f(0.62, 0.09, 0.04), 0.06);
      const x = std.abs(std.fract(q.x / 1.1 + 0.5) - 0.5) * 1.1;
      const pylon = std.max(x - 0.028, std.abs(p.y - 0.38) - 0.5);
      const deck = std.abs(p.y - 0.2) - 0.022;
      const sag = 0.24 + (0.86 - 0.24) * (1 - x / 0.55) ** 2;
      const rope = std.max(std.abs(p.y - sag) * 0.6 - 0.008, -x);
      const hanger = std.max(
        std.max(std.abs(std.fract(q.x * 12) - 0.5) / 12 - 0.004, p.y - sag),
        0.2 - p.y,
      );
      color = over(color, red, std.min(std.min(pylon, deck), std.min(rope, hanger)));
      const lamps = std.length(d.vec2f((std.fract(q.x * 7) - 0.5) / 7, p.y - 0.25)) - 0.012;
      color = over(color, std.mix(color, d.vec3f(1.2, 0.8, 0.35), night), lamps);
      const rise = hill(q.x, -1.3, 0.9, 0.42) + hill(q.x, 1.9, 0.6, 0.2) - 0.2;
      color = blocks(
        color,
        p - d.vec2f(0, rise),
        d.vec3f(0.85, 0.6, 0.42),
        d.vec4f(0.17, 0.02, 0.2, 7),
        0.02,
        0.7,
      );
      break;
    }
    case 4: {
      // Snow on table mountains, and a row of painted houses
      const back = ridge(p.x, 0.2, 0.95);
      const snow = std.mix(
        d.vec3f(0.24, 0.25, 0.3),
        d.vec3f(0.86, 0.9, 0.96),
        std.smoothstep(-0.12, 0.1, p.y - back * 0.62 + std.sin(p.x * 19) * 0.05),
      );
      color = over(color, lit(snow, 0.25), p.y - back);
      color = over(color, lit(d.vec3f(0.8, 0.86, 0.94), 0.05), p.y - hill(q.x, 0.6, 1.6, 0.16));
      const wide = 0.27;
      const at = q.x / wide + 0.5;
      const cell = std.floor(at);
      const x = (std.fract(at) - 0.5) * wide;
      const hue = std.fract(cell * 0.31 + 0.1);
      const wall = std.select(
        std.select(d.vec3f(0.62, 0.08, 0.05), d.vec3f(0.85, 0.46, 0.06), hue > 0.33),
        d.vec3f(0.07, 0.2, 0.36),
        hue > 0.66,
      );
      const house = std.max(p.y - 0.17 - (0.115 - std.abs(x)) * 1.3, std.abs(x) - 0.105);
      const eave = std.max(house, 0.14 + (0.115 - std.abs(x)) * 1.3 - p.y);
      color = over(color, lit(wall, 0), house);
      color = over(color, lit(d.vec3f(0.92, 0.95, 1), 0), eave);
      const pane = std.max(std.abs(std.abs(x) - 0.045) - 0.02, std.abs(p.y - 0.12) - 0.028);
      color = over(
        color,
        std.mix(lit(d.vec3f(0.08), 0), d.vec3f(1.2, 0.72, 0.25), std.saturate(night + 0.25)),
        pane,
      );
      color = over(color, lit(d.vec3f(0.84, 0.88, 0.95), 0), p.y - 0.03);
      break;
    }
    case 5: {
      // A thorn tree on the plain, a giraffe, and the towers beyond
      color = blocks(color, p, d.vec3f(0.42, 0.4, 0.4), d.vec4f(0.16, 0.05, 0.62, 11), 0.58, 0);
      color = over(
        color,
        lit(d.vec3f(0.42, 0.32, 0.12), 0.12),
        p.y - 0.1 - 0.02 * std.sin(p.x * 3),
      );
      const trunk =
        std.min(
          sdLine(q, d.vec2f(0.06, 0), d.vec2f(0, 0.45)),
          std.min(
            sdLine(q, d.vec2f(0, 0.4), d.vec2f(-0.24, 0.68)),
            sdLine(q, d.vec2f(0, 0.4), d.vec2f(0.26, 0.7)),
          ),
        ) - 0.02;
      const flat = d.vec2f(1, 3.1);
      const crown =
        std.min(
          sdDisk((q - d.vec2f(-0.18, 0.72)) * flat, 0.32),
          std.min(
            sdDisk((q - d.vec2f(0.24, 0.76)) * flat, 0.3),
            sdDisk((q - d.vec2f(0.02, 0.83)) * flat, 0.3),
          ),
        ) / 3.1;
      const g = q - d.vec2f(0.62, 0.06);
      let neck = sdLine(g, d.vec2f(0, 0.24), d.vec2f(0.12, 0.6)) - 0.022;
      neck = std.min(neck, sdLine(g, d.vec2f(0.12, 0.6), d.vec2f(0.19, 0.57)) - 0.022);
      neck = std.min(neck, sdBox2d(g - d.vec2f(-0.09, 0.24), d.vec2f(0.09, 0.03)) - 0.02);
      const legs = std.max(
        std.min(std.abs(std.abs(g.x + 0.09) - 0.09), std.abs(std.abs(g.x + 0.09) - 0.06)) - 0.009,
        std.abs(g.y - 0.11) - 0.13,
      );
      const bright = lit(d.vec3f(0.62, 0.33, 0.1), 0.02);
      color = over(color, bright, std.min(neck, legs));
      color = over(color, lit(d.vec3f(0.07, 0.1, 0.03), 0.02), std.min(trunk, crown));
      break;
    }
    case 6: {
      // The Himalaya, brick houses, and a stupa with its flags
      const back = 0.22 + ridge(p.x, 0.63, 0.74);
      const snow = std.mix(
        d.vec3f(0.2, 0.22, 0.3),
        d.vec3f(0.95, 0.96, 1),
        std.smoothstep(0.26, 0.42, p.y + std.sin(p.x * 23) * 0.04),
      );
      color = over(color, lit(snow, 0.32), p.y - back);
      color = over(color, lit(d.vec3f(0.1, 0.19, 0.1), 0.4), p.y - 0.2 - ridge(p.x, 0.9, 0.2));
      color = blocks(color, p, d.vec3f(0.5, 0.21, 0.12), d.vec4f(0.18, 0.06, 0.32, 2), 0.06, 0);
      const dome = std.max(
        sdDisk((q - d.vec2f(0, 0.2)) * d.vec2f(1, 1.25), 0.34) / 1.25,
        0.16 - q.y,
      );
      color = over(
        color,
        lit(d.vec3f(0.92, 0.9, 0.84), 0),
        std.min(dome, sdBox2d(q - d.vec2f(0, 0.1), d.vec2f(0.42, 0.08))),
      );
      const gold = lit(d.vec3f(0.95, 0.58, 0.1), 0) + d.vec3f(0.5, 0.26, 0.05) * night;
      const spire = std.max(
        std.abs(q.x) - 0.09 * std.saturate((0.98 - q.y) * 2.6),
        std.abs(q.y - 0.78) - 0.2,
      );
      color = over(
        color,
        gold,
        std.min(sdBox2d(q - d.vec2f(0, 0.52), d.vec2f(0.095, 0.06)), spire),
      );
      const eye = std.length(d.vec2f(std.abs(q.x) - 0.045, (q.y - 0.53) * 1.8)) - 0.022;
      color = over(color, d.vec3f(0.02, 0.05, 0.16), eye);
      const run = std.abs(q.x) / 0.95;
      const line = 0.95 - run * 0.85 - std.sin(std.saturate(run) * Math.PI) * 0.12;
      const flag = std.max(
        std.max(
          std.abs(std.fract(q.x * 13) - 0.5) / 13 - 0.028,
          std.abs(q.y - line + 0.035) - 0.033,
        ),
        std.abs(q.x) - 0.95,
      );
      const dye = std.fract(std.floor(q.x * 13) * 0.2 + 0.01) * 5;
      const cloth = std.select(
        std.select(
          std.select(d.vec3f(0.05, 0.2, 0.6), d.vec3f(0.85), dye > 1),
          d.vec3f(0.75, 0.05, 0.05),
          dye > 2,
        ),
        std.select(d.vec3f(0.05, 0.4, 0.12), d.vec3f(0.95, 0.62, 0.04), dye > 4),
        dye > 3,
      );
      color = over(color, lit(cloth, 0), flag);
      break;
    }
    case 7: {
      // A volcano, a red and white lattice tower, and blocks to the edge
      const cone = std.min(
        0.98 - std.abs(p.x + mark * 0.55) * 0.62 + 0.09 * p.x * p.x,
        0.86 + std.sin(p.x * 40) * 0.012,
      );
      const snow = std.smoothstep(0.56, 0.64, p.y + std.sin(p.x * 31) * 0.05);
      color = over(
        color,
        lit(std.mix(d.vec3f(0.12, 0.16, 0.28), d.vec3f(0.95), snow), 0.45),
        p.y - cone,
      );
      color = blocks(color, p, d.vec3f(0.4, 0.42, 0.5), d.vec4f(0.17, 0.12, 0.6, 14), 0.3, 0);
      const x = std.abs(q.x);
      const leg = 0.03 + 0.26 * std.exp(-q.y * 3);
      let tower = std.max(x - leg, q.y - 1.12);
      tower = std.max(tower, -std.max(x - leg + 0.045, q.y - 0.55));
      const brace = std.max(
        std.abs(std.fract(q.y * 7 + 0.3) - 0.5) / 7 - 0.012,
        std.max(x - leg, q.y - 0.55),
      );
      tower = std.min(std.min(tower, brace), std.max(x - 0.012, std.abs(q.y - 1.2) - 0.15));
      tower = std.min(tower, sdBox2d(q - d.vec2f(0, 0.56), d.vec2f(0.1, 0.035)));
      const band = std.step(0.5, std.fract(q.y * 3.2 + 0.35));
      const paint = std.mix(d.vec3f(0.85, 0.1, 0.03), d.vec3f(0.92, 0.9, 0.86), band);
      color = over(color, lit(paint, 0) + paint * d.vec3f(1.1, 0.7, 0.4) * night * 0.8, tower);
      color = blocks(color, p, d.vec3f(0.3, 0.3, 0.37), d.vec4f(0.21, 0.06, 0.36, 21), 0.02, 0);
      break;
    }
    default: {
      // A broadcast needle, an old volcano, and sails in the harbour
      color = over(
        color,
        lit(d.vec3f(0.11, 0.2, 0.12), 0.45),
        p.y - 0.34 * std.exp(-std.abs(p.x + mark * 0.9) * 1.6),
      );
      color = blocks(color, p, d.vec3f(0.45, 0.5, 0.55), d.vec4f(0.15, 0.08, 0.48, 17), 0.22, 0);
      const x = std.abs(q.x);
      let needle = std.max(x - 0.032, q.y - 0.95);
      const pod =
        opSmoothUnion(
          sdBox2d(q - d.vec2f(0, 0.93), d.vec2f(0.095, 0.03)),
          sdBox2d(q - d.vec2f(0, 1.01), d.vec2f(0.06, 0.02)),
          0.04,
        ) - 0.012;
      needle = std.min(needle, std.max(x - 0.012, std.abs(q.y - 1.2) - 0.22));
      color = over(color, lit(d.vec3f(0.8, 0.82, 0.84), 0), needle);
      color = over(
        color,
        lit(d.vec3f(0.6, 0.64, 0.7), 0) + d.vec3f(0.1, 0.9, 0.8) * night * 0.8,
        pod,
      );
      color = sea(color, p, d.vec3f(0.02, 0.15, 0.17));
      for (let i = 0; i < 3; i++) {
        const s =
          p -
          d.vec2f(
            (d.f32(i) - 1.1) * 0.85 + std.sin(outdoors.$.seconds * 0.12 + d.f32(i)) * 0.1,
            -0.1 - d.f32(i % 2) * 0.06,
          );
        const sail = std.max(std.max(-s.y + 0.02, s.x + s.y * 0.42 - 0.12), -s.x - 0.015);
        color = over(color, lit(d.vec3f(0.95, 0.93, 0.88), 0), sail);
        color = over(
          color,
          lit(d.vec3f(0.5, 0.06, 0.04), 0),
          std.max(std.abs(s.y) - 0.014, std.abs(s.x - 0.03) - 0.075 + s.y * -1),
        );
      }
    }
  }
  return color;
};
