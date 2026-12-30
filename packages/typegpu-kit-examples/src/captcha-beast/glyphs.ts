// The characters as shapes: how much ink each one leaves in six regions of a cell, measured from
// the font's own distance field, and the function that draws one sharp at any size

import { type Baked, type Font } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';

/**
 * Six regions of a cell, two across and three down, as centres from its top left corner. The left
 * ones hang lower than the right ones, which tells `/` from `\` and leaves few gaps between them.
 * After Alex Harri, "ASCII characters are not pixels".
 */
export const REGIONS = [
  [0.26, 0.21],
  [0.74, 0.15],
  [0.26, 0.53],
  [0.74, 0.47],
  [0.26, 0.85],
  [0.74, 0.79],
] as const;
/** Regions just outside a cell: two above, three down either side and two below. */
export const AROUND = [
  [0.26, -0.13],
  [0.74, -0.15],
  [-0.24, 0.21],
  [1.24, 0.15],
  [-0.24, 0.53],
  [1.24, 0.47],
  [-0.24, 0.85],
  [1.24, 0.79],
  [0.26, 1.15],
  [0.74, 1.13],
] as const;
/** A region's radius in cell widths. */
export const RADIUS = 0.27;

/** Em to a cell's height, and the baseline's height in a cell. */
const EM = 1.0;
const BASELINE = 0.245;
/** Widest a character draws, in cell widths. Wider ones are condensed, as a monospaced font does. */
const WIDEST = 1.02;
/** Taps across a region where a character is measured. */
const TAPS = 9;

/** ASCII without the characters so wide that a cell would crush them. */
const CHARACTERS = Array.from({ length: 95 }, (_, i) => String.fromCharCode(32 + i)).filter(
  (character) => !'@%MWmw'.includes(character),
);

export const Character = d.struct({
  /** Ink in the six regions, each from 0 to 1 over the whole font. */
  upper: d.vec3f,
  lower: d.vec3f,
  /** Left, bottom, right and top of its quad in a cell, y up, and where that is in the atlas. */
  plane: d.vec4f,
  uv: d.vec4f,
});

const median = (a: number, b: number, c: number) =>
  Math.max(Math.min(a, b), Math.min(Math.max(a, b), c));

/** Measures and uploads the characters. `aspect` is a cell's width over its height. */
export function createGlyphs(root: TgpuRoot, font: Font, baked: Baked, aspect: number) {
  const { width, height, distanceRange } = font.data.atlas;
  /** Texels in an em. */
  const texels = font.data.source.emSize;

  const placed = CHARACTERS.map((character) => {
    const { advance, plane, atlas } = font.data.glyphs[character] ?? font.data.missing;
    if (!plane || !atlas) return undefined;
    const em = EM / aspect;
    const squeeze = Math.min(1, WIDEST / (advance * em));
    const x = (at: number) => 0.5 + (at - advance / 2) * em * squeeze;
    const y = (at: number) => BASELINE + at * EM;
    return { plane: [x(plane[0]), y(plane[1]), x(plane[2]), y(plane[3])] as const, atlas };
  });

  /** Signed distance in em from the edge of a character at a point of its cell, y down. */
  const distanceAt = (k: number, u: number, v: number) => {
    const glyph = placed[k];
    if (!glyph) return -1;
    const [left, bottom, right, top] = glyph.plane;
    const across = (u - left) / (right - left);
    const down = (top - (1 - v)) / (top - bottom);
    if (across <= 0 || across >= 1 || down <= 0 || down >= 1) return -1;
    const px = glyph.atlas[0] + across * (glyph.atlas[2] - glyph.atlas[0]);
    const py = glyph.atlas[1] + down * (glyph.atlas[3] - glyph.atlas[1]);
    const at = (Math.min(height - 1, Math.floor(py)) * width + Math.floor(px)) * 4;
    const [r, g, b] = [baked.atlas[at]!, baked.atlas[at + 1]!, baked.atlas[at + 2]!];
    return ((median(r, g, b) / 255 - 0.5) * distanceRange) / texels;
  };

  const measured = (weight: number) => {
    const inks = CHARACTERS.map((_, k) =>
      REGIONS.map(([cx, cy]) => {
        let ink = 0;
        let taps = 0;
        for (let j = 0; j < TAPS; j++) {
          for (let i = 0; i < TAPS; i++) {
            const x = ((i + 0.5) / TAPS) * 2 - 1;
            const y = ((j + 0.5) / TAPS) * 2 - 1;
            if (x * x + y * y > 1) continue;
            taps++;
            if (distanceAt(k, cx + x * RADIUS, cy + y * RADIUS * aspect) + weight > 0) ink++;
          }
        }
        return ink / taps;
      }),
    );
    // Each region counts from none to the most that any character fills of it
    const most = REGIONS.map((_, i) => Math.max(...inks.map((ink) => ink[i]!)));
    return inks.map((ink) => ink.map((value, i) => value / most[i]!));
  };

  const rows = (weight: number) =>
    measured(weight).map((ink, k) => {
      const { plane, atlas } = placed[k] ?? { plane: [0, 0, 0, 0], atlas: [0, 0, 0, 0] };
      return {
        upper: d.vec3f(ink[0], ink[1], ink[2]),
        lower: d.vec3f(ink[3], ink[4], ink[5]),
        plane: d.vec4f(...(plane as [number, number, number, number])),
        uv: d.vec4f(atlas[0]! / width, atlas[1]! / height, atlas[2]! / width, atlas[3]! / height),
      };
    });

  const table = root.createReadonly(d.arrayOf(Character, CHARACTERS.length));
  const heavy = root.createUniform(d.f32);
  const atlas = font.atlas.createView(d.texture2d(d.f32));
  const sampler = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  /** Ink of character `k` at `at`, a point of a cell `tall` pixels high from its top left corner. */
  const inkAt = (k: number, at: d.v2f, tall: number) => {
    'use gpu';
    const plane = table.$[k]!.plane;
    const uv = table.$[k]!.uv;
    const local = d.vec2f(
      (at.x - plane.x) / std.max(plane.z - plane.x, 1e-4),
      (plane.w - 1 + at.y) / std.max(plane.w - plane.y, 1e-4),
    );
    const inside = std.all(std.gt(local, d.vec2f())) && std.all(std.lt(local, d.vec2f(1)));
    const texel = std.textureSampleLevel(atlas.$, sampler.$, std.mix(uv.xy, uv.zw, local), 0);
    const middle = std.max(std.min(texel.x, texel.y), std.min(std.max(texel.x, texel.y), texel.z));
    const em = ((middle - 0.5) * distanceRange) / texels + heavy.$;
    return std.select(0, std.saturate(em * tall * EM + 0.5), inside);
  };

  return {
    table,
    count: CHARACTERS.length,
    inkAt,
    /** Thickens every stroke by `weight` em on each side, and measures the characters again. */
    setWeight(weight: number) {
      table.write(rows(weight));
      heavy.write(weight);
    },
  };
}

export type Glyphs = ReturnType<typeof createGlyphs>;
