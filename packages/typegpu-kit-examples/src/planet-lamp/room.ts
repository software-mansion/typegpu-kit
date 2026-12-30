import { perlin2d, perlin3d } from '@typegpu/noise';
import { opSmoothUnion, sdCapsule, sdSphere } from '@typegpu/sdf';
import { d, std, tgpu, type TgpuUniform } from 'typegpu';
import { createCat } from './cat.ts';
import { GLOBE, WALL, type Stage } from './stage.ts';
import { board, books, frame, linen, pot, POT_AT } from './things.ts';

/** What a ray meets, for its paint. */
export const [WALLS, TABLE, BRASS, FUR, LEAF, POT, LINEN, BOARD, BOOK] = [
  0, 1, 2, 3, 4, 5, 6, 7, 8,
];

const CROWN = d.vec3f(2.55, 1.75, -1);
const CROWN_REACH = 1.75;

/** Leaves: where the blade starts from the pot's middle, and which way it runs and faces. */
const LEAVES = (
  [
    [-0.35, 1.25, 0.1, -0.75, 0.7, 0.15, 0.62],
    [0.05, 1.7, -0.05, -0.18, 1, 0.05, 0.72],
    [0.4, 1.35, 0, 0.62, 0.8, -0.1, 0.66],
    [-0.5, 1, 0.25, -0.75, 0.45, 0.5, 0.48],
    [0.55, 0.95, 0.2, 0.9, 0.42, 0.3, 0.48],
    [-0.1, 1.1, 0.35, -0.3, 0.55, 0.75, 0.5],
    [0.25, 0.95, -0.35, 0.5, 0.75, -0.5, 0.6],
    [-0.3, 1.55, -0.25, -0.6, 0.85, -0.3, 0.6],
  ] as const
).map(([x, y, z, ax, ay, az, long]) => {
  const along = std.normalize(d.vec3f(ax, ay, az));
  const side = std.normalize(std.cross(along, d.vec3f(0.15, 0.25, 1)));
  return { root: d.vec4f(x, y, z, long), along: d.vec4f(along, 0), side: d.vec4f(side, 0) };
});
const Leaf = d.struct({ root: d.vec4f, along: d.vec4f, side: d.vec4f });
const leaves = tgpu.const(d.arrayOf(Leaf, LEAVES.length), LEAVES);

/** The bedroom as one distance field, lit by nothing but the lamp. */
export function createRoom(stage: TgpuUniform<typeof Stage>) {
  const cat = createCat(stage);

  const plant = (p: d.v3f) => {
    'use gpu';
    const away = sdSphere(p - CROWN, CROWN_REACH);
    if (away > 0.4) return away;
    let near = d.f32(10);
    const q = p - POT_AT;
    for (let i = d.u32(0); i < LEAVES.length; i++) {
      const root = leaves.$[i].root;
      const sway = std.sin(stage.$.time * 0.9 + d.f32(i) * 1.7) * 0.02;
      const from = root.xyz + d.vec3f(sway, 0, sway * 0.5);
      const along = leaves.$[i].along.xyz;
      const side = leaves.$[i].side.xyz;
      near = std.min(near, sdCapsule(q, d.vec3f(0, 0.62, 0), from, 0.022));
      const face = std.cross(along, side);
      const v = q - from;
      const long = root.w;
      const round = std.length(v - along * long) - long;
      if (round > 0.3) {
        near = std.min(near, round);
        continue;
      }
      const x = std.dot(v, along) - long;
      const y = std.abs(std.dot(v, side));
      const droop = (x + long) * (x + long) * 0.16 + y * 0.25;
      const z = std.dot(v, face) + droop;
      // A lens: two circles that meet at the leaf's tips
      const wide = 0.3 * long + 0.08;
      const bulge = (long * long - wide * wide) / (2 * wide);
      const lens = std.length(d.vec2f(x, y + bulge)) - (bulge + wide);
      const blade = std.length(d.vec2f(std.max(lens, 0), z)) - 0.012;
      near = std.min(near, blade * 0.8);
    }
    return near;
  };

  const brass = (at: d.v3f) => {
    'use gpu';
    const p = at - d.vec3f(stage.$.rock * at.y, 0, 0);
    const across = std.length(p.xz);
    const foot =
      std.length(std.max(d.vec2f(across - 0.62, std.abs(p.y - 0.06) - 0.03), d.vec2f())) - 0.03;
    const neck =
      std.length(
        std.max(
          d.vec2f(across - (0.34 + (p.y - 0.3) * (p.y - 0.3) * 1.6), std.abs(p.y - 0.28) - 0.2),
          d.vec2f(),
        ),
      ) - 0.015;
    const ring = std.length(d.vec2f(across - 0.655, p.y - 0.68)) - 0.05;
    const cup = std.max(std.abs(std.length(p - GLOBE) - 1.045) - 0.025, p.y - 0.68);
    const knob =
      std.length(
        d.vec2f(std.length(p.yz - d.vec2f(0.3, 0)), std.max(std.abs(p.x - 0.52) - 0.1, 0)),
      ) - 0.085;
    return std.min(std.min(opSmoothUnion(foot, neck, 0.08), std.min(ring, cup)), knob);
  };

  /** Everything that throws a shadow. */
  const casters = (p: d.v3f) => {
    'use gpu';
    let near = std.min(cat.field(p), std.min(plant(p), pot(p)));
    near = std.min(near, std.min(linen(p), board(p)));
    return std.min(near, std.min(books(p), frame(p)));
  };

  /** What a ray has to be marched to: all but the wall and the table, which it meets at once. */
  const solids = (p: d.v3f) => {
    'use gpu';
    return std.min(casters(p), brass(p));
  };

  const field = (p: d.v3f) => {
    'use gpu';
    return std.min(solids(p), std.min(p.y, p.z - WALL));
  };

  /** Which solid a point lies on. */
  const kindAt = (p: d.v3f) => {
    'use gpu';
    const e = 0.007;
    if (cat.field(p) < e) return FUR;
    if (brass(p) < e) return BRASS;
    if (plant(p) < e) return LEAF;
    if (pot(p) < e) return POT;
    if (linen(p) < e) return LINEN;
    if (board(p) < e) return BOARD;
    return BOOK;
  };

  /** Colour in xyz and roughness in w. */
  const paint = (p: d.v3f, kind: number) => {
    'use gpu';
    if (kind === FUR) return d.vec4f(cat.paint(p), 0.9);
    if (kind === TABLE) {
      const flow = perlin2d.sample(p.xz * d.vec2f(0.35, 1.6));
      const ring = std.sin((p.z * 5 + flow * 2.4) * 3.1) * 0.5 + 0.5;
      const pore = perlin2d.sample(p.xz * d.vec2f(5, 90)) * 0.5 + 0.5;
      const wood = std.mix(
        d.vec3f(0.26, 0.135, 0.07),
        d.vec3f(0.43, 0.25, 0.14),
        ring * 0.26 + pore * 0.4,
      );
      return d.vec4f(wood, 0.28 + pore * 0.14);
    }
    if (kind === BRASS) return d.vec4f(0.5, 0.26, 0.07, 0.2);
    if (kind === LEAF) {
      const vein = perlin3d.sample(p * 5) * 0.4;
      return d.vec4f(d.vec3f(0.12, 0.3, 0.13) * (1 + vein), 0.45);
    }
    if (kind === POT) return d.vec4f(0.74, 0.7, 0.66, 0.4);
    if (kind === LINEN) return d.vec4f(0.8, 0.77, 0.74, 0.95);
    if (kind === BOARD) return d.vec4f(0.33, 0.36, 0.42, 0.95);
    if (kind === BOOK) {
      if (p.z < -1.8) {
        // A print of a small planet and its orbits
        const q = p.xy - d.vec2f(3.6, 3.1);
        if (std.max(std.abs(q.x) - 0.7, std.abs(q.y) - 0.9) > 0)
          return d.vec4f(0.1, 0.07, 0.05, 0.5);
        const r = std.length((q - d.vec2f(0, 0.05)) * d.vec2f(1, 1.02));
        const orbit =
          std.smoothstep(0.014, 0.006, std.abs(std.fract(r * 6) - 0.5) / 6) * std.step(r, 0.56);
        const dot =
          std.smoothstep(0.17, 0.16, r) +
          std.smoothstep(0.07, 0.06, std.length(q - d.vec2f(0.3, 0.33)));
        const ink = std.saturate(dot + orbit * 0.8 * std.step(0.2, r));
        return d.vec4f(std.mix(d.vec3f(0.78, 0.72, 0.62), d.vec3f(0.13, 0.15, 0.24), ink), 0.7);
      }
      const upper = p.y > 0.195;
      const page = std.step(0.02, std.abs(std.fract(p.y * 40) - 0.5));
      const cloth = std.select(d.vec3f(0.16, 0.25, 0.3), d.vec3f(0.62, 0.24, 0.16), upper);
      return d.vec4f(cloth * (0.9 + page * 0.1), 0.7);
    }
    const plaster = perlin2d.sample(p.xy * 1.3) * 0.05 + perlin2d.sample(p.xy * 9) * 0.03;
    return d.vec4f(d.vec3f(0.56, 0.53, 0.52) * (1 + plaster), 0.95);
  };

  return { field, solids, casters, kindAt, paint, eyes: cat.eyes };
}

export type Room = ReturnType<typeof createRoom>;
