// Shape-aware ASCII, after Alex Harri's "ASCII characters are not pixels": a cell takes its glyph by
// what lies where in it. The picture's nine regions in a cell, sharpened at edges against the ring of
// regions around them, are compared with what each glyph covers of its own nine

import { randf } from '@typegpu/noise';
import { d, std, type TgpuUniform } from 'typegpu';
import { Board, TEXELS } from './board.ts';
import { REGIONS, Shape, SIDE, type Legends } from './legends.ts';
import { lightnessOf, MATTERS, Palette } from './palette.ts';
import type { Picture } from './picture.ts';

/** Regions across a cell with the ring of its neighbours' around it, and samples in one region. */
const RING = SIDE + 2;
const TAPS = TEXELS / SIDE;

/** Contrast: against what lies past the cell, and within it. */
const EDGE_POWER = 2.6;
const OWN_POWER = 1.35;
/** The difference in lightness that calls for a legend at full strength, and the least for one. */
export const FULL = 0.3;
export const LEAST = 0.05;
/** How far an engraved line is from its cap in lightness. */
const LINE = 0.3;
/** How much farther a glyph may be than the nearest one and still be chosen. */
const TASTE = 2;
/** A legend stays until another is this much nearer. */
const KEEP = 0.72;

export const Wanted = d.struct({
  shape: Shape,
  /** Over 0 when the legend is lighter than the cap. */
  way: d.f32,
  /** The largest difference in lightness between the cap and a region. */
  most: d.f32,
  matter: d.u32,
  level: d.u32,
  /** The matter the legend is of. */
  other: d.u32,
  height: d.f32,
});

export function createMatching(options: {
  readonly board: TgpuUniform<typeof Board>;
  readonly palette: TgpuUniform<typeof Palette>;
  readonly picture: Picture;
  readonly legends: Legends;
}) {
  const { board, palette, picture, legends } = options;

  /** Reads a cell of the picture: its cap, and the shape that is left for the legend. */
  const read = (middle: d.v2f, worn: number) => {
    'use gpu';
    const last = board.$.size * TEXELS + d.vec2i(TEXELS - 1, -1);
    const corner = d.vec2i(std.round((middle - d.vec2f(board.$.origin) - 0.5) * TEXELS));
    /** Lightness and engraved lines, over each region and at each texel of the cell itself. */
    const light = d.arrayOf(d.vec2f, RING * RING)();
    const texels = d.arrayOf(d.vec3f, TEXELS * TEXELS)();
    const votes = d.arrayOf(d.f32, MATTERS)();
    const tones = d.arrayOf(d.f32, MATTERS)();
    let height = d.f32(0);
    let own = d.u32(0);
    for (let r = d.u32(0); r < RING * RING; r++) {
      const at = d.vec2i(d.i32(r % RING), d.i32(std.intdiv(r, RING))) - 1;
      const inner = at.x >= 0 && at.y >= 0 && at.x < SIDE && at.y < SIDE;
      for (let tap = d.u32(0); tap < TAPS * TAPS; tap++) {
        const inside = d.vec2i(d.vec2u(tap % TAPS, std.intdiv(tap, TAPS)));
        const spot = std.clamp(corner + at * TAPS + inside, d.vec2i(), last);
        const texel = std.textureLoad(picture.view.$, spot, 0);
        const kind = d.u32(texel.x + 0.5);
        const along = std.saturate(texel.y) * 2;
        const lower = d.u32(std.min(along, 1));
        const color = std.mix(
          palette.$.ramps[kind * 3 + lower],
          palette.$.ramps[kind * 3 + lower + 1],
          along - d.f32(lower),
        );
        const shade = lightnessOf(color);
        light[r] += d.vec2f(shade, texel.w) / (TAPS * TAPS);
        if (inner) {
          votes[kind] += 1;
          tones[kind] += texel.y;
          height += texel.z;
          texels[own] = d.vec3f(shade, texel.w, texel.x);
          own++;
        }
      }
    }
    let matter = d.u32(0);
    for (let i = d.u32(1); i < MATTERS; i++) {
      if (votes[i] > votes[matter]) matter = i;
    }
    const tone = tones[matter] / votes[matter];
    let level = d.u32(std.clamp(tone * 3, 0, 2.99));
    // A cap that sits near the border of two shades keeps the one it has
    if (std.intdiv(worn, 3) === matter && std.abs(tone * 3 - (d.f32(worn % 3) + 0.5)) < 0.68) {
      level = worn % 3;
    }
    const cap = lightnessOf(palette.$.ramps[matter * 3 + level]);

    const way = std.select(d.f32(-1), d.f32(1), cap < 0.52);

    // Lines are cut dark into light caps and light into dark ones
    const over = d.arrayOf(d.f32, RING * RING)();
    for (let r = d.u32(0); r < RING * RING; r++) {
      over[r] = light[r].x - cap + light[r].y * way * LINE;
    }
    let sum = d.f32(0);
    let strongest = d.f32(0);
    let other = matter;
    for (let i = d.u32(0); i < TEXELS * TEXELS; i++) {
      const apart = texels[i].x - cap + texels[i].y * way * LINE;
      sum += apart * std.abs(apart);
      if (std.abs(apart) > strongest) {
        strongest = std.abs(apart);
        other = d.u32(texels[i].z + 0.5);
      }
    }

    const found = Wanted();
    found.way = std.select(d.f32(-1), d.f32(1), sum > 0);
    found.matter = matter;
    found.level = level;
    found.other = other;
    found.height = height / (TEXELS * TEXELS);
    for (let k = d.u32(0); k < REGIONS; k++) {
      const x = (k % SIDE) + 1;
      const y = std.intdiv(k, SIDE) + 1;
      let value = std.max(over[y * RING + x] * found.way, 0);
      // An edge that goes on past the cell is sharpened against what is there
      let beyond = value;
      for (let n = d.u32(0); n < 9; n++) {
        const nx = x + (n % 3) - 1;
        const ny = y + std.intdiv(n, 3) - 1;
        if (nx === 0 || ny === 0 || nx === RING - 1 || ny === RING - 1) {
          beyond = std.max(beyond, over[ny * RING + nx] * found.way);
        }
      }
      if (beyond > 1e-3) {
        value = beyond * std.pow(value / beyond, EDGE_POWER);
      }
      found.shape[k] = value;
      found.most = std.max(found.most, value);
    }
    const strength = std.min(found.most / FULL, 1);
    for (let k = d.u32(0); k < REGIONS; k++) {
      const share = found.shape[k] / std.max(found.most, 1e-3);
      found.shape[k] = strength * std.pow(share, OWN_POWER);
    }
    return found;
  };

  /** How unlike a glyph's shape and the wanted one are. */
  const apartFrom = (legend: number, wanted: d.Infer<typeof Wanted>) => {
    'use gpu';
    let shape = d.f32(0);
    let weight = d.f32(0);
    for (let k = d.u32(0); k < REGIONS; k++) {
      const off = wanted.shape[k] - legends.shapes.$[legend][k];
      shape += off * off;
      weight += off;
    }
    // By brightness alone, as plain ASCII art does it, only the total counts
    return std.mix(weight * weight, shape, board.$.byShape);
  };

  /**
   * The glyph nearest to a shape. Each `cell` favours other glyphs among those that are about as
   * near, so a long edge reads as text and not as one letter over and over.
   */
  const nearestTo = (wanted: d.Infer<typeof Wanted>, now: number, cell: d.v2i) => {
    'use gpu';
    randf.seed2(d.vec2f(cell));
    let best = d.u32(now);
    let least = d.f32(1e3);
    if (now < legends.choices) {
      least = apartFrom(now, wanted) * KEEP;
    }
    for (let legend = d.u32(0); legend < legends.choices; legend++) {
      const apart = apartFrom(legend, wanted) * (1 + randf.sample() * TASTE);
      if (apart < least) {
        least = apart;
        best = legend;
      }
    }
    return best;
  };

  /** How high the picture stands at a point of the board. */
  const heightAt = (at: d.v2f) => {
    'use gpu';
    const last = board.$.size * TEXELS + d.vec2i(TEXELS - 1, -1);
    const texel = d.vec2i((at - d.vec2f(board.$.origin)) * TEXELS);
    return std.textureLoad(picture.view.$, std.clamp(texel, d.vec2i(), last), 0).z;
  };

  return { read, heightAt, nearestTo };
}

export type Matching = ReturnType<typeof createMatching>;
