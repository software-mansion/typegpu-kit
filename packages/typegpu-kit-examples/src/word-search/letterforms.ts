// The newspaper's capitals, a fat face with thick stems, hairlines and slab serifs, drawn from
// rectangles, ellipses and strokes for the kit to bake

import type { text } from '@typegpu/kit';

/** Whether a point of the letter is inked. Capitals stand from y = 0 to 1. */
type Shape = (x: number, y: number) => boolean;

/** Widths of a stem, a hairline and a light stem, and how far a serif reaches past its stem. */
const STEM = 0.235;
const HAIR = 0.075;
const LIGHT = 0.1;
const REACH = 0.075;
/** How far a round letter goes past the line. */
const OVER = 0.015;
/** Space to either side of a letter. */
const SIDE = 0.05;

const rect =
  (x0: number, y0: number, x1: number, y1: number): Shape =>
  (x, y) =>
    x >= x0 && x <= x1 && y >= y0 && y <= y1;

const ellipse =
  (cx: number, cy: number, rx: number, ry: number): Shape =>
  (x, y) =>
    ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1;

const any =
  (...shapes: readonly Shape[]): Shape =>
  (x, y) =>
    shapes.some((shape) => shape(x, y));

const both =
  (a: Shape, b: Shape): Shape =>
  (x, y) =>
    a(x, y) && b(x, y);

const less =
  (a: Shape, ...cut: readonly Shape[]): Shape =>
  (x, y) =>
    a(x, y) && !cut.some((shape) => shape(x, y));

/** A bar whose ends are level, from `x0` to `x1` at `y0`, to `x2` to `x3` at `y1`. */
const slant =
  (y0: number, x0: number, x1: number, y1: number, x2: number, x3: number): Shape =>
  (x, y) => {
    const t = (y - y0) / (y1 - y0);
    return t >= 0 && t <= 1 && x >= x0 + (x2 - x0) * t && x <= x1 + (x3 - x1) * t;
  };

/** A stroke along a smooth curve through `points`, each with its width there. */
const stroke = (points: readonly (readonly [x: number, y: number, width: number])[]): Shape => {
  const dots: [number, number, number][] = [];
  const at = (i: number) => points[Math.min(Math.max(i, 0), points.length - 1)]!;
  for (let i = 0; i + 1 < points.length; i++) {
    for (let k = 0; k <= 24; k++) {
      const t = k / 24;
      const [a, b, c, e] = [at(i - 1), at(i), at(i + 1), at(i + 2)];
      const mix = (axis: 0 | 1 | 2) =>
        b[axis] +
        0.5 *
          t *
          (c[axis] -
            a[axis] +
            t *
              (2 * a[axis] -
                5 * b[axis] +
                4 * c[axis] -
                e[axis] +
                t * (3 * (b[axis] - c[axis]) + e[axis] - a[axis])));
      dots.push([mix(0), mix(1), (mix(2) / 2) ** 2]);
    }
  }
  return (x, y) => dots.some(([px, py, r]) => (x - px) ** 2 + (y - py) ** 2 <= r);
};

/** A serif under or over a stem from `x0` to `x1`, with soft brackets into it. */
const serif = (x0: number, x1: number, top: boolean, left = REACH, right = REACH): Shape => {
  const slab = top
    ? rect(x0 - left, 1 - HAIR, x1 + right, 1)
    : rect(x0 - left, 0, x1 + right, HAIR);
  const bracket = 0.055;
  const level = (y: number) => (top ? 1 - HAIR - y : y - HAIR);
  return any(slab, (x, y) => {
    const up = level(y);
    if (up < 0 || up > bracket) return false;
    const spread = bracket - Math.sqrt(bracket ** 2 - (bracket - up) ** 2);
    return x >= x0 - Math.min(spread, left) && x <= x1 + Math.min(spread, right);
  });
};

const stem = (x0: number, width = STEM, left = REACH, right = REACH): Shape =>
  any(
    rect(x0, 0, x0 + width, 1),
    serif(x0, x0 + width, true, left, right),
    serif(x0, x0 + width, false, left, right),
  );

/** A bowl from a stem's edge at `x0` round to `x1`, hairline above and below. */
const bowl = (x0: number, x1: number, y0: number, y1: number, thick = STEM): Shape => {
  const [middle, half] = [(y0 + y1) / 2, (y1 - y0) / 2];
  const bend = Math.min((x1 - x0) * 0.62, half * 1.05);
  const xm = x1 - bend;
  return less(
    any(rect(x0, y0, xm, y1), both(ellipse(xm, middle, bend, half), rect(xm, y0, x1, y1))),
    rect(x0, y0 + HAIR, xm, y1 - HAIR),
    both(
      ellipse(xm, middle, Math.max(bend - thick, 0.02), half - HAIR),
      rect(xm - 0.01, y0, x1, y1),
    ),
  );
};

/** A ring, thick at its sides and thin above and below. */
const ring = (width: number, thick = STEM): Shape =>
  less(
    ellipse(width / 2, 0.5, width / 2, 0.5 + OVER),
    ellipse(width / 2, 0.5, width / 2 - thick, 0.5 + OVER - HAIR * 0.8),
  );

/** The arms' ends: a beak down from the top at `x`, or up from the line. */
const beak = (x: number, top: boolean, tall = 0.26): Shape =>
  top ? slant(1 - tall, x - 0.045, x, 1, x - 0.15, x) : slant(0, x - 0.15, x, tall, x - 0.045, x);

const arms = (x0: number, wide: number, bottom: boolean): Shape => {
  const middle = any(
    rect(x0 + STEM, 0.48, x0 + STEM + 0.2, 0.48 + HAIR),
    rect(x0 + STEM + 0.16, 0.38, x0 + STEM + 0.23, 0.655),
  );
  const top = any(rect(x0, 1 - HAIR, wide, 1), beak(wide, true));
  return bottom
    ? any(top, middle, rect(x0, 0, wide + 0.03, HAIR), beak(wide + 0.03, false, 0.3))
    : any(top, middle);
};

const L = REACH;
const round = less(ring(0.86), rect(0.52, 0.3, 0.9, 0.7));
const v = (x: number, wide: number, fat = STEM + 0.03): Shape => {
  const foot = x + wide * 0.54;
  return any(
    slant(0, foot - 0.05, foot + 0.03, 1, x + L, x + L + fat),
    slant(0, foot - 0.05, foot + 0.03, 1, x + wide - L - LIGHT * 0.9, x + wide - L),
  );
};
const vSerifs = (x: number, wide: number, fat = STEM + 0.03): Shape =>
  any(
    serif(x + L, x + L + fat, true, L, L * 0.8),
    serif(x + wide - L - LIGHT * 0.9, x + wide - L, true, L * 1.2, L),
  );

/** Each letter's width and shape. */
const LETTERS: Readonly<Record<string, readonly [number, Shape]>> = {
  A: [
    0.98,
    any(
      slant(0, 0.62, 0.62 + STEM + 0.04, 1, 0.4, 0.55),
      slant(0, L + 0.03, L + 0.03 + LIGHT * 0.9, 1, 0.43, 0.5),
      rect(0.22, 0.27, 0.72, 0.27 + HAIR),
      serif(L + 0.03, L + 0.03 + LIGHT * 0.9, false, L * 1.3, L * 1.3),
      serif(0.62, 0.62 + STEM + 0.04, false),
    ),
  ],
  B: [0.86, any(stem(L, STEM, L, 0), bowl(L + 0.1, 0.8, 0.5, 1), bowl(L + 0.1, 0.86, 0, 0.575))],
  C: [
    0.84,
    any(
      round,
      slant(0.67, 0.75, 0.81, 1 + OVER, 0.69, 0.81),
      stroke([
        [0.55, 0.03, 0.08],
        [0.72, 0.1, 0.07],
        [0.82, 0.29, 0.06],
      ]),
    ),
  ],
  D: [0.92, any(stem(L, STEM, L, 0), bowl(L + 0.1, 0.92, 0, 1, STEM + 0.01))],
  E: [0.83, any(stem(L, STEM, L, 0), arms(L, 0.78, true))],
  F: [0.78, any(stem(L), arms(L, 0.76, false))],
  G: [
    0.95,
    any(
      round,
      slant(0.67, 0.75, 0.81, 1 + OVER, 0.69, 0.81),
      rect(0.61, 0.02, 0.61 + STEM, 0.42),
      rect(0.52, 0.42 - HAIR, 0.95, 0.42),
      rect(0.42, -OVER, 0.62, HAIR - OVER),
    ),
  ],
  H: [
    1.02,
    any(stem(L), stem(1.02 - L - STEM), rect(L, 0.47, 1.02 - L, 0.47 + HAIR)),
  ],
  I: [STEM + 2 * L, stem(L)],
  J: [
    0.68,
    any(
      rect(0.33, 0.25, 0.33 + STEM, 1),
      serif(0.33, 0.33 + STEM, true),
      both(
        less(ellipse(0.29, 0.26, 0.275, 0.275), ellipse(0.23, 0.27, 0.1, 0.21)),
        rect(-1, -1, 1, 0.26),
      ),
      ellipse(0.12, 0.23, 0.11, 0.11),
    ),
  ],
  K: [
    1,
    any(
      stem(L),
      slant(0.36, L + STEM - 0.04, L + STEM + 0.07, 1, 0.74, 0.83),
      slant(0, 0.66, 0.66 + STEM + 0.05, 0.6, 0.4, 0.55),
      serif(0.745, 0.835, true, L * 1.4, L * 1.2),
      serif(0.67, 0.67 + STEM + 0.03, false, L, 0.05),
    ),
  ],
  L: [0.8, any(stem(L, STEM, L, L), rect(L, 0, 0.8, HAIR), beak(0.8, false, 0.36))],
  M: [
    1.2,
    any(
      rect(L + 0.02, 0, L + 0.02 + HAIR, 1),
      slant(0, 0.52, 0.6, 1, L, L + STEM + 0.05),
      slant(0, 0.53, 0.59, 1, 0.89, 0.97),
      rect(1.2 - L - STEM, 0, 1.2 - L, 1),
      serif(L + 0.02, L + 0.02 + HAIR, false, L * 1.2, L * 1.2),
      serif(1.2 - L - STEM, 1.2 - L, false),
      rect(0, 1 - HAIR, L + 0.2, 1),
      rect(0.9, 1 - HAIR, 1.2, 1),
    ),
  ],
  N: [
    1,
    any(
      rect(L + 0.02, 0, L + 0.02 + HAIR, 1),
      slant(0, 0.74, 0.87, 1, L, L + STEM + 0.06),
      rect(0.8, 0, 0.8 + HAIR, 1),
      serif(L + 0.02, L + 0.02 + HAIR, false, L * 1.2, L * 1.2),
      serif(0.8, 0.8 + HAIR, true, L * 1.4, L * 1.4),
      rect(0, 1 - HAIR, L + 0.2, 1),
    ),
  ],
  O: [0.92, ring(0.92, STEM + 0.01)],
  P: [0.83, any(stem(L, STEM, L, L), bowl(L + 0.1, 0.83, 0.42, 1))],
  Q: [
    0.92,
    any(
      ring(0.92, STEM + 0.01),
      stroke([
        [0.4, 0.17, 0.08],
        [0.52, 0.14, 0.17],
        [0.68, -0.09, 0.17],
        [0.88, -0.1, 0.07],
      ]),
    ),
  ],
  R: [
    0.98,
    any(
      stem(L, STEM, L, L),
      bowl(L + 0.1, 0.82, 0.47, 1),
      stroke([
        [0.45, 0.5, 0.07],
        [0.6, 0.45, 0.16],
        [0.69, 0.27, 0.22],
        [0.75, 0.11, 0.19],
        [0.93, 0.07, 0.07],
      ]),
    ),
  ],
  S: [
    0.76,
    any(
      stroke([
        [0.66, 0.8, 0.06],
        [0.54, 0.95, 0.075],
        [0.35, 0.965, 0.09],
        [0.18, 0.82, 0.19],
        [0.24, 0.62, 0.24],
        [0.5, 0.43, 0.26],
        [0.59, 0.21, 0.2],
        [0.42, 0.035, 0.09],
        [0.21, 0.05, 0.075],
        [0.075, 0.23, 0.06],
      ]),
      slant(0.7, 0.65, 0.695, 1 + OVER, 0.6, 0.695),
      slant(-OVER, 0.045, 0.14, 0.33, 0.045, 0.085),
    ),
  ],
  T: [
    0.86,
    any(
      stem(0.43 - STEM / 2),
      rect(0, 1 - HAIR, 0.86, 1),
      beak(0.86, true, 0.3),
      (x, y) => beak(0.86, true, 0.3)(0.86 - x, y),
    ),
  ],
  U: [
    0.98,
    any(
      rect(L, 0.32, L + STEM, 1),
      serif(L, L + STEM, true),
      rect(0.79, 0.32, 0.79 + HAIR, 1),
      serif(0.79, 0.79 + HAIR, true, L * 1.4, L * 1.4),
      both(
        less(ellipse(0.47, 0.33, 0.395, 0.345), ellipse(0.55, 0.36, 0.242, 0.285)),
        rect(0, -1, 2, 0.33),
      ),
    ),
  ],
  V: [0.96, any(v(0, 0.96), vSerifs(0, 0.96))],
  W: [
    1.36,
    any(v(0, 0.82, STEM), v(0.52, 0.84, STEM), vSerifs(0, 0.82, STEM), vSerifs(0.52, 0.84, STEM)),
  ],
  X: [
    0.98,
    any(
      slant(0, 0.6, 0.6 + STEM + 0.05, 1, L + 0.02, L + STEM + 0.07),
      slant(0, L + 0.03, L + 0.12, 1, 0.76, 0.85),
      serif(0.6, 0.6 + STEM + 0.05, false, L * 0.8, L * 0.8),
      serif(L + 0.02, L + STEM + 0.07, true, L * 0.8, L * 0.8),
      serif(L + 0.03, L + 0.12, false, L * 1.2, L * 1.4),
      serif(0.76, 0.85, true, L * 1.4, L * 1.1),
    ),
  ],
  Y: [
    0.95,
    any(
      rect(0.37, 0, 0.37 + STEM, 0.46),
      serif(0.37, 0.37 + STEM, false),
      slant(0.4, 0.37, 0.37 + STEM, 1, L, L + STEM + 0.04),
      slant(0.4, 0.5, 0.6, 1, 0.77, 0.86),
      serif(L, L + STEM + 0.04, true, L, L * 0.8),
      serif(0.77, 0.86, true, L * 1.2, L),
    ),
  ],
  Z: [
    0.82,
    any(
      slant(0, 0, STEM + 0.05, 1, 0.8 - STEM - 0.05, 0.8),
      rect(0.05, 1 - HAIR, 0.8, 1),
      rect(0, 0, 0.82, HAIR),
      (x, y) => beak(0.77, true, 0.28)(0.82 - x, y),
      beak(0.82, false, 0.32),
    ),
  ],
  '.': [0.24, ellipse(0.12, 0.11, 0.12, 0.12)],
  ',': [
    0.26,
    any(
      ellipse(0.12, 0.11, 0.12, 0.12),
      stroke([
        [0.19, 0.08, 0.1],
        [0.2, -0.06, 0.07],
        [0.1, -0.17, 0.04],
      ]),
    ),
  ],
  '-': [0.4, rect(0.03, 0.36, 0.37, 0.48)],
  "'": [0.22, slant(0.66, 0.08, 0.14, 1, 0.01, 0.21)],
  '!': [0.26, any(slant(0.34, 0.09, 0.17, 1, 0, 0.26), ellipse(0.13, 0.11, 0.12, 0.12))],
};

/** Every character the page can print, the alphabet first. */
export const CHARACTERS = `${Object.keys(LETTERS).join('')} `;
export const ALPHABET = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ';

/** Pixels a capital is high, drawn, and how many of them make a texel. */
const CAPITAL = 156;
const DETAIL = 3;
/** Samples to a pixel along each side. */
const FINE = 2;
/** Room below the line, for Q and the comma, and above for round letters. */
const BELOW = 0.22;
const ABOVE = 0.04;
const SPACE = 0.36;

const PAIRS = ['AV', 'VA', 'AW', 'WA', 'AT', 'TA', 'AY', 'YA', 'LT', 'LY', 'LV', 'PA', 'FA'];

/** Draws the letters for `text.bake`. An em is as high as a capital. */
export const letterforms: text.Drawer = {
  emSize: CAPITAL,
  detail: DETAIL,
  ascender: CAPITAL * 1.1,
  descender: -CAPITAL * 0.3,
  capHeight: CAPITAL,
  draw(character) {
    const letter = LETTERS[character];
    if (!letter) {
      return { advance: SPACE * CAPITAL, left: 0, top: 0, width: 0, height: 0, coverage: [] };
    }
    const [wide, shape] = letter;
    const width = Math.ceil(wide * CAPITAL) + 2;
    const height = Math.ceil((1 + BELOW + ABOVE) * CAPITAL);
    const coverage = new Uint8Array(width * height);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        let inked = 0;
        for (let k = 0; k < FINE * FINE; k++) {
          const px = (x - 1 + ((k % FINE) + 0.5) / FINE) / CAPITAL;
          const py = 1 + ABOVE - (y + (Math.floor(k / FINE) + 0.5) / FINE) / CAPITAL;
          if (shape(px, py)) inked++;
        }
        coverage[y * width + x] = (inked / (FINE * FINE)) * 255;
      }
    }
    return {
      advance: (wide + SIDE * 2) * CAPITAL,
      left: Math.round(SIDE * CAPITAL) - 1,
      top: Math.round((1 + ABOVE) * CAPITAL),
      width,
      height,
      coverage,
    };
  },
  kerning: (first, second) => (PAIRS.includes(first + second) ? -0.13 * CAPITAL : 0),
};
