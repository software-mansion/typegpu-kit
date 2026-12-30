// The rounded lettering printed on the fabrics: strokes, measured into a distance atlas on the CPU

import { d, std, type TgpuRoot } from 'typegpu';

type Point = readonly [x: number, y: number];
/** A line through points, and the radius it adds to the pen's. */
type Stroke = readonly [points: readonly Point[], extra?: number];

/** Points along an ellipse's arc, in degrees clockwise from the right. */
const arc = (x: number, y: number, rx: number, ry: number, from: number, to: number): Point[] =>
  Array.from({ length: 29 }, (_, i) => {
    const angle = ((from + ((to - from) * i) / 28) * Math.PI) / 180;
    return [x + Math.cos(angle) * rx, y + Math.sin(angle) * ry];
  });
const line = (...points: number[]): Point[] =>
  Array.from({ length: points.length / 2 }, (_, i) => [points[i * 2]!, points[i * 2 + 1]!]);

/** Glyphs one unit tall with y down, on strokes a pen follows. */
const STROKES: Readonly<Record<string, readonly Stroke[]>> = {
  '0': [[[...arc(0.3, 0.3, 0.3, 0.3, 180, 360), ...arc(0.3, 0.7, 0.3, 0.3, 0, 180), [0, 0.3]]]],
  '1': [[line(0.06, 0.2, 0.32, 0, 0.32, 1)]],
  '2': [[[...arc(0.3, 0.29, 0.29, 0.29, 185, 395), [0, 1], [0.6, 1]]]],
  '3': [[[...arc(0.29, 0.25, 0.26, 0.25, 205, 450)]], [[...arc(0.29, 0.73, 0.3, 0.27, 270, 510)]]],
  '4': [[line(0.46, 1, 0.46, 0, 0, 0.7, 0.64, 0.7)]],
  '5': [[[[0.54, 0], [0.08, 0], [0.04, 0.46], ...arc(0.28, 0.69, 0.31, 0.31, 235, 505)]]],
  '6': [[arc(0.3, 0.69, 0.3, 0.31, 0, 360)], [line(0.03, 0.57, 0.42, 0)]],
  '7': [[line(0, 0, 0.6, 0, 0.2, 1)]],
  '8': [[arc(0.3, 0.24, 0.24, 0.24, 0, 360)], [arc(0.3, 0.74, 0.3, 0.26, 0, 360)]],
  '9': [[arc(0.3, 0.31, 0.3, 0.31, 0, 360)], [line(0.57, 0.43, 0.18, 1)]],
  '*': [
    [line(0.3, 0.14, 0.3, 0.86)],
    [line(-0.01, 0.32, 0.61, 0.68)],
    [line(-0.01, 0.68, 0.61, 0.32)],
  ],
  '#': [
    [line(0.24, 0.08, 0.12, 0.92)],
    [line(0.54, 0.08, 0.42, 0.92)],
    [line(-0.02, 0.35, 0.68, 0.35)],
    [line(-0.06, 0.66, 0.64, 0.66)],
  ],
  // A handset, for the call key
  '>': [
    [arc(0.72, 0.14, 0.66, 0.66, 88, 182)],
    [line(0.06, 0.12, 0.13, 0.3), 0.07],
    [line(0.56, 0.73, 0.74, 0.8), 0.07],
  ],
  '+': [[line(0.3, 0.2, 0.3, 0.8)], [line(0, 0.5, 0.6, 0.5)]],
  A: [[line(0, 1, 0.33, 0, 0.66, 1)], [line(0.12, 0.66, 0.54, 0.66)]],
  B: [
    [[[0, 0.48], [0, 0], ...arc(0.3, 0.24, 0.24, 0.24, 270, 450), [0, 0.48]]],
    [[[0, 0.48], ...arc(0.32, 0.74, 0.27, 0.26, 270, 450), [0, 1], [0, 0.48]]],
  ],
  C: [[arc(0.36, 0.5, 0.36, 0.5, 318, 42)]],
  D: [[[[0, 0], ...arc(0.18, 0.5, 0.42, 0.5, 270, 450), [0, 1], [0, 0]]]],
  E: [[line(0.5, 0, 0, 0, 0, 1, 0.5, 1)], [line(0, 0.5, 0.42, 0.5)]],
  F: [[line(0.5, 0, 0, 0, 0, 1)], [line(0, 0.5, 0.42, 0.5)]],
  G: [[[...arc(0.36, 0.5, 0.36, 0.5, 315, 20), [0.7, 0.54], [0.42, 0.54]]]],
  H: [[line(0, 0, 0, 1)], [line(0.58, 0, 0.58, 1)], [line(0, 0.5, 0.58, 0.5)]],
  I: [[line(0.1, 0, 0.1, 1)]],
  J: [[[[0.44, 0], ...arc(0.22, 0.76, 0.22, 0.24, 0, 160)]]],
  K: [[line(0, 0, 0, 1)], [line(0.54, 0, 0, 0.6)], [line(0.2, 0.4, 0.58, 1)]],
  L: [[line(0, 0, 0, 1, 0.48, 1)]],
  M: [[line(0, 1, 0, 0, 0.36, 0.62, 0.72, 0, 0.72, 1)]],
  N: [[line(0, 1, 0, 0, 0.58, 1, 0.58, 0)]],
  O: [[arc(0.38, 0.5, 0.38, 0.5, 0, 360)]],
  P: [[[[0, 1], [0, 0], ...arc(0.28, 0.28, 0.28, 0.28, 270, 450), [0, 0.56]]]],
  Q: [[arc(0.38, 0.5, 0.38, 0.5, 0, 360)], [line(0.46, 0.7, 0.76, 1.04)]],
  R: [
    [[[0, 1], [0, 0], ...arc(0.28, 0.27, 0.28, 0.27, 270, 450), [0, 0.54]]],
    [line(0.26, 0.54, 0.56, 1)],
  ],
  S: [[[...arc(0.28, 0.25, 0.27, 0.25, 335, 90), ...arc(0.28, 0.75, 0.29, 0.25, 270, 515)]]],
  T: [[line(0, 0, 0.64, 0)], [line(0.32, 0, 0.32, 1)]],
  U: [[[[0, 0], ...arc(0.29, 0.7, 0.29, 0.3, 180, 0), [0.58, 0]]]],
  V: [[line(0, 0, 0.33, 1, 0.66, 0)]],
  W: [[line(0, 0, 0.23, 1, 0.46, 0.2, 0.69, 1, 0.92, 0)]],
  X: [[line(0, 0, 0.6, 1)], [line(0.6, 0, 0, 1)]],
  Y: [[line(0, 0, 0.32, 0.5, 0.64, 0)], [line(0.32, 0.5, 0.32, 1)]],
  Z: [[line(0, 0, 0.58, 0, 0, 1, 0.58, 1)]],
};

const NAMES = Object.keys(STROKES);
const CELL = 96;
const COLUMNS = 8;
const ROWS = Math.ceil(NAMES.length / COLUMNS);
/** A cell's side in glyph heights, and the distance its texels span. */
const SPAN = 1.6;
const REACH = 0.25;

const toSegment = (x: number, y: number, a: Point, b: Point) => {
  const dx = b[0] - a[0];
  const dy = b[1] - a[1];
  const along = ((x - a[0]) * dx + (y - a[1]) * dy) / Math.max(dx * dx + dy * dy, 1e-9);
  const t = Math.min(Math.max(along, 0), 1);
  return Math.hypot(x - a[0] - dx * t, y - a[1] - dy * t);
};

const widthOf = (name: string) => {
  const xs = STROKES[name]!.flatMap(([points]) => points.map(([x]) => x));
  return [Math.min(...xs), Math.max(...xs)] as const;
};

function measure(): Uint8Array {
  const width = CELL * COLUMNS;
  const texels = new Uint8Array(width * CELL * ROWS).fill(255);
  const scale = CELL / SPAN;
  NAMES.forEach((name, slot) => {
    const [low, high] = widthOf(name);
    const middle = (low + high) / 2;
    const corner = Math.floor(slot / COLUMNS) * CELL * width + (slot % COLUMNS) * CELL;
    /** The texel column or row at a distance from the cell's middle. */
    const texel = (away: number) =>
      Math.min(Math.max(Math.round(away * scale + CELL / 2), 0), CELL);
    for (const [points, extra = 0] of STROKES[name]!) {
      const reach = REACH + extra;
      for (let i = 1; i < points.length; i++) {
        const a = points[i - 1]!;
        const b = points[i]!;
        // Only texels a segment can be nearest to are measured from it
        const right = texel(Math.max(a[0], b[0]) + reach - middle);
        const bottom = texel(Math.max(a[1], b[1]) + reach - 0.5);
        for (let v = texel(Math.min(a[1], b[1]) - reach - 0.5); v < bottom; v++) {
          for (let u = texel(Math.min(a[0], b[0]) - reach - middle); u < right; u++) {
            const x = (u + 0.5 - CELL / 2) / scale + middle;
            const y = (v + 0.5 - CELL / 2) / scale + 0.5;
            const away = Math.min(Math.max(toSegment(x, y, a, b) - extra, -0.1), REACH);
            const at = corner + v * width + u;
            texels[at] = Math.min(texels[at]!, Math.round((away + 0.1) * (255 / (REACH + 0.1))));
          }
        }
      }
    }
  });
  return texels;
}

/** The atlas slot of a character, or -1. */
export const slotOf = (name: string) => NAMES.indexOf(name);
/** How far the pen moves on after a character, in its height. */
export const advanceOf = (name: string) => {
  const [low, high] = widthOf(name);
  return high - low + 0.3;
};

export function createGlyphs(root: TgpuRoot) {
  const atlas = root
    .createTexture({ size: [CELL * COLUMNS, CELL * ROWS], format: 'r8unorm' })
    .$usage('sampled', 'render');
  atlas.write(measure());
  const view = atlas.createView(d.texture2d(d.f32));
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  return {
    /**
     * The distance from the middle line of glyph `slot`'s strokes at `at`, in heights from the
     * glyph's middle with y down.
     */
    distance: (slot: number, at: d.v2f) => {
      'use gpu';
      const cell = d.vec2f(d.f32(slot % COLUMNS), std.floor(d.f32(slot) / COLUMNS));
      const edge = 0.5 - 1 / CELL;
      const inside = std.clamp(at / SPAN, d.vec2f(-edge), d.vec2f(edge)) + 0.5;
      const uv = (cell + inside) / d.vec2f(COLUMNS, ROWS);
      return std.textureSampleLevel(view.$, smooth.$, uv, 0).x * (REACH + 0.1) - 0.1;
    },
  };
}

export type Glyphs = ReturnType<typeof createGlyphs>;
