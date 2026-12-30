// The product studio: a sun through a large window, soft boxes for the caps to mirror, and shadows
// marched over the heights of the keys, so they are as sharp or as soft as the distance makes them

import { d, std, type TgpuUniform } from 'typegpu';
import { Board, CAP, cellAt, shiftOf } from './board.ts';
import type { Cells } from './cells.ts';
import { COLUMNS, ROWS } from './layout.ts';
import { Palette } from './palette.ts';

/** The way to the sun, from the far left. */
const SUN = std.normalize(d.vec3f(-0.62, 0.74, -0.42));
const SUNLIGHT = d.vec3f(2.05, 1.86, 1.62);
const SKY = d.vec3f(0.66, 0.67, 0.74);
/** Light that comes back up off the caps and the floor. */
const BOUNCE = d.vec3f(0.36, 0.26, 0.22);
/** Steps of a shadow's march, the first one's length in keys and how much longer each next one is. */
const MARCH = { steps: 15, first: 0.1, growth: 1.19 };
/** How far in from a cell's border a cap's skirt and the rim of its top are. */
const TAPER = { skirt: 0.03, rim: 0.15 };

/** The case: how far it reaches past the keys, and its height. */
export const CASE = { reach: 0.62, gap: 0.07, height: 0.62 };

/** What the studio shows in a direction: two soft boxes over a dim room. */
const roomAt = (way: d.v3f) => {
  'use gpu';
  const at = way.xz / std.max(way.y, 0.08);
  const box = std.abs(at - d.vec2f(-0.6, -1.36)) - d.vec2f(0.8, 0.36);
  const strip = std.abs(at - d.vec2f(1.5, -0.5)) - d.vec2f(0.16, 1.1);
  const lit = std.smoothstep(0.34, -0.26, std.max(box.x, box.y)) * 5.5;
  const side = std.smoothstep(0.34, -0.2, std.max(strip.x, strip.y)) * 2.4;
  return d.vec3f(1, 0.97, 0.93) * (0.3 + std.saturate(way.y) * 0.35 + lit + side);
};

export function createStudio(options: {
  readonly board: TgpuUniform<typeof Board>;
  readonly palette: TgpuUniform<typeof Palette>;
  readonly cells: Cells;
}) {
  const { board, palette, cells } = options;
  const heights = cells.heights.buffer.as('readonly');

  /** Distance from the ordinary keyboard's keys, below 0 over them. */
  const pastKeys = (at: d.v2f) => {
    'use gpu';
    const half = d.vec2f(COLUMNS, ROWS) / 2;
    const off = std.abs(at - board.$.home - half) - half;
    return std.length(std.max(off, d.vec2f())) + std.min(std.max(off.x, off.y), 0);
  };

  /** How high something stands over a point of the floor. */
  const topAt = (at: d.v2f) => {
    'use gpu';
    const cell = cellAt(at);
    const inside = d.vec2f(at.x - shiftOf(cell.y) - d.f32(cell.x), at.y - d.f32(cell.y));
    const inset = std.min(0.5 - std.abs(inside.x - 0.5), 0.5 - std.abs(inside.y - 0.5));
    // Together, the caps of the ordinary keyboard are one block to the light
    const slope = std.saturate((inset - TAPER.skirt) / (TAPER.rim - TAPER.skirt) + board.$.casing);
    if (slope <= 0 || (board.$.casing > 0.02 && pastKeys(at) > 0)) return d.f32(-9);
    return heights.$[cells.slotOf(cell)] + CAP * slope;
  };

  const sunAt = (from: d.v3f) => {
    'use gpu';
    let hidden = d.f32(0);
    let far = d.f32(0);
    let step = d.f32(MARCH.first);
    for (let i = d.u32(0); i < MARCH.steps; i++) {
      far += step;
      step *= MARCH.growth;
      const at = from + SUN * far;
      const over = topAt(at.xz) - at.y;
      hidden = std.max(hidden, std.smoothstep(-0.02 - far * 0.03, 0.1 + far * 0.1, over));
      if (board.$.casing > 0.02) {
        const soft = 0.05 + far * 0.24;
        const block = std.smoothstep(soft, -soft, pastKeys(at.xz) - CASE.reach + 0.05);
        const under = CASE.height - (1 - board.$.casing) * 1.4 - at.y;
        hidden = std.max(hidden, block * std.smoothstep(-0.02, 0.12, under));
      }
    }
    return 1 - hidden;
  };

  /** The share of the sky that the keys around leave open. */
  const skyAt = (at: d.v3f) => {
    'use gpu';
    let closed = d.f32(0);
    const cell = cellAt(at.xz);
    const x = at.x - shiftOf(cell.y) - d.f32(cell.x);
    const z = at.z - d.f32(cell.y);
    for (let i = d.u32(0); i < 4; i++) {
      const way = std.select(d.f32(1), d.f32(-1), (i & 1) === 0);
      const side = std.select(d.vec2f(0, way), d.vec2f(way, 0), i < 2);
      const along = std.select(z, x, i < 2);
      const away = std.select(along, 1 - along, way > 0);
      const over = heights.$[cells.slotOf(cellAt(at.xz + side))] + CAP - at.y;
      closed += std.saturate(over * 0.62) * std.saturate(1.15 - away);
    }
    if (board.$.casing > 0.02) {
      const past = pastKeys(at.xz);
      const low = std.saturate(1 - at.y / CASE.height) * board.$.casing;
      const near = std.exp(-std.max(past - CASE.reach, 0) * 1.1) * 1.25 * low;
      closed = std.mix(closed, near, std.smoothstep(0, CASE.gap, past));
    }
    return 1 - std.min(closed * 0.33, 0.9);
  };

  return {
    pastKeys,

    /**
     * Lights a surface at `at` that faces `normal`, seen along `way`. `buried` darkens what lies
     * deep between the caps, and `gloss` sets how much it mirrors.
     */
    light: (albedo: d.v3f, at: d.v3f, normal: d.v3f, way: d.v3f, buried: number, gloss: number) => {
      'use gpu';
      const facing = std.saturate(std.dot(normal, SUN) * 0.92 + 0.08);
      let sun = d.f32(0);
      if (facing > 0) {
        sun = facing * sunAt(at + normal * 0.03);
      }
      const open = skyAt(at) * buried;
      const sky = std.mix(BOUNCE * (0.5 + palette.$.floor), SKY, normal.y * 0.5 + 0.5) * open;
      const sheen = 0.045 + 0.5 * std.pow(1 - std.saturate(-std.dot(normal, way)), 5);
      const mirrored = roomAt(std.reflect(way, normal)) * sheen * gloss * open;
      return albedo * (SUNLIGHT * sun * (0.35 + open * 0.65) + sky) * 0.62 + mirrored;
    },
  };
}

export type Studio = ReturnType<typeof createStudio>;
