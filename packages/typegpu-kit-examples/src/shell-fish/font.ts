// A monospaced font drawn with a round pen, as paths in a 10 by 20 cell: capitals stand from 3.2 to
// 15.4, small letters from 7.8, and tails hang to 19

/** Cell width and height in the units the paths are written in. */
export const EM = { width: 10, height: 20 };

/**
 * `M x y` lifts the pen, `L x y` draws a line, `Q cx cy x y` a curve and `E cx cy rx ry from to` an
 * arc in degrees, clockwise from the right.
 */
const PATHS: Readonly<Record<string, string>> = {
  a: 'M 2.6 9 Q 3.2 7.8 5 7.8 Q 7.8 7.8 7.8 10.4 L 7.8 15.4 M 7.8 11.2 L 4.8 11.2 Q 2 11.2 2 13.3 Q 2 15.4 4.6 15.4 Q 6.6 15.4 7.8 13.6',
  b: 'M 2.2 3 L 2.2 15.4 E 5.1 11.6 2.9 3.8 0 360',
  c: 'E 5.3 11.6 3.1 3.8 48 312',
  d: 'M 7.8 3 L 7.8 15.4 E 4.9 11.6 2.9 3.8 0 360',
  e: 'M 2.2 11.5 L 7.9 11.5 E 5.1 11.6 2.9 3.8 180 360 E 5.1 11.6 2.9 3.8 42 180',
  f: 'M 8 3.6 Q 7.4 3.2 6.6 3.2 Q 4.4 3.2 4.4 5.8 L 4.4 15.4 M 2 8 L 7.6 8',
  g: 'E 4.9 11.4 2.9 3.6 0 360 M 7.8 7.8 L 7.8 16 Q 7.8 19 5 19 Q 3.2 19 2.4 18',
  h: 'M 2.2 3 L 2.2 15.4 M 2.2 10.8 Q 2.8 7.8 5.2 7.8 Q 7.8 7.8 7.8 10.8 L 7.8 15.4',
  i: 'M 3 8 L 5.2 8 L 5.2 15.4 M 2.4 15.4 L 8 15.4 E 5 4.4 0.4 0.4 0 360',
  j: 'M 3.2 8 L 6.4 8 L 6.4 16.2 Q 6.4 19 4 19 Q 3 19 2.4 18.6 E 6.2 4.4 0.4 0.4 0 360',
  k: 'M 2.4 3 L 2.4 15.4 M 7.6 7.8 L 2.4 12.4 M 4.3 10.8 L 8 15.4',
  l: 'M 2.6 3.2 L 5 3.2 L 5 13 Q 5 15.4 7.2 15.4 L 8 15.4',
  m: 'M 1.8 7.8 L 1.8 15.4 M 1.8 9.8 Q 2.2 7.8 3.6 7.8 Q 5 7.8 5 9.8 L 5 15.4 M 5 9.8 Q 5.4 7.8 6.8 7.8 Q 8.2 7.8 8.2 9.8 L 8.2 15.4',
  n: 'M 2.2 7.8 L 2.2 15.4 M 2.2 10.8 Q 2.8 7.8 5.2 7.8 Q 7.8 7.8 7.8 10.8 L 7.8 15.4',
  o: 'E 5 11.6 3 3.8 0 360',
  p: 'M 2.2 7.8 L 2.2 19 E 5.1 11.6 2.9 3.8 0 360',
  q: 'M 7.8 7.8 L 7.8 19 E 4.9 11.6 2.9 3.8 0 360',
  r: 'M 2.8 7.8 L 2.8 15.4 M 2.8 11 Q 3.4 7.8 6.2 7.8 Q 7.4 7.8 8 8.6',
  s: 'M 7.6 9 Q 6.8 7.8 5 7.8 Q 2.4 7.8 2.4 9.7 Q 2.4 11.3 5 11.6 Q 7.8 11.9 7.8 13.5 Q 7.8 15.4 5 15.4 Q 3 15.4 2.2 14',
  t: 'M 4.2 4.4 L 4.2 12.8 Q 4.2 15.4 6.4 15.4 Q 7.4 15.4 8 15 M 2 7.8 L 7.6 7.8',
  u: 'M 2.2 7.8 L 2.2 12.4 Q 2.2 15.4 4.8 15.4 Q 7.2 15.4 7.8 12.4 M 7.8 7.8 L 7.8 15.4',
  v: 'M 2 7.8 L 5 15.4 L 8 7.8',
  w: 'M 1.6 7.8 L 3.2 15.4 L 5 9.4 L 6.8 15.4 L 8.4 7.8',
  x: 'M 2.2 7.8 L 7.8 15.4 M 7.8 7.8 L 2.2 15.4',
  y: 'M 2 7.8 L 5.1 15 M 8 7.8 L 5 15.6 Q 3.9 19 2 19',
  z: 'M 2.4 7.8 L 7.6 7.8 L 2.3 15.4 L 7.8 15.4',
  A: 'M 1.8 15.4 L 5 3.2 L 8.2 15.4 M 3 11.2 L 7 11.2',
  B: 'M 2.3 3.2 L 2.3 15.4 L 5 15.4 Q 8 15.4 8 12 Q 8 8.9 5 8.9 L 2.3 8.9 M 5 8.9 Q 7.5 8.9 7.5 6 Q 7.5 3.2 5 3.2 L 2.3 3.2',
  C: 'E 5.3 9.3 3.2 6.1 50 310',
  D: 'M 2.3 3.2 L 2.3 15.4 L 4.4 15.4 Q 8 15.4 8 9.3 Q 8 3.2 4.4 3.2 L 2.3 3.2',
  E: 'M 7.8 3.2 L 2.5 3.2 L 2.5 15.4 L 7.8 15.4 M 2.5 9 L 7 9',
  F: 'M 7.8 3.2 L 2.5 3.2 L 2.5 15.4 M 2.5 9.2 L 7 9.2',
  G: 'E 5.2 9.3 3.2 6.1 60 308 M 7.2 14 L 7.9 13 L 7.9 9.8 L 5.4 9.8',
  H: 'M 2.2 3.2 L 2.2 15.4 M 7.8 3.2 L 7.8 15.4 M 2.2 9.2 L 7.8 9.2',
  I: 'M 2.6 3.2 L 7.4 3.2 M 5 3.2 L 5 15.4 M 2.6 15.4 L 7.4 15.4',
  J: 'M 3.4 3.2 L 7.4 3.2 L 7.4 11.6 Q 7.4 15.4 4.6 15.4 Q 2.4 15.4 2 13',
  K: 'M 2.3 3.2 L 2.3 15.4 M 7.8 3.2 L 2.3 10.4 M 4.2 8.2 L 8.1 15.4',
  L: 'M 2.6 3.2 L 2.6 15.4 L 7.9 15.4',
  M: 'M 1.9 15.4 L 1.9 3.2 L 5 10 L 8.1 3.2 L 8.1 15.4',
  N: 'M 2.2 15.4 L 2.2 3.2 L 7.8 15.4 L 7.8 3.2',
  O: 'E 5 9.3 3.1 6.1 0 360',
  P: 'M 2.3 15.4 L 2.3 3.2 L 5 3.2 Q 8 3.2 8 6.6 Q 8 10 5 10 L 2.3 10',
  Q: 'E 5 9.3 3.1 6.1 0 360 M 5.4 12.6 L 8 17.2',
  R: 'M 2.3 15.4 L 2.3 3.2 L 5 3.2 Q 7.9 3.2 7.9 6.4 Q 7.9 9.6 5 9.6 L 2.3 9.6 M 5 9.6 L 8.1 15.4',
  S: 'M 7.7 5.2 Q 7 3.2 5 3.2 Q 2.2 3.2 2.2 6.1 Q 2.2 8.5 5 9.2 Q 7.9 9.9 7.9 12.4 Q 7.9 15.4 5 15.4 Q 2.8 15.4 2.1 13.2',
  T: 'M 1.9 3.2 L 8.1 3.2 M 5 3.2 L 5 15.4',
  U: 'M 2.2 3.2 L 2.2 11.4 Q 2.2 15.4 5 15.4 Q 7.8 15.4 7.8 11.4 L 7.8 3.2',
  V: 'M 1.9 3.2 L 5 15.4 L 8.1 3.2',
  W: 'M 1.6 3.2 L 3 15.4 L 5 6.6 L 7 15.4 L 8.4 3.2',
  X: 'M 2 3.2 L 8 15.4 M 8 3.2 L 2 15.4',
  Y: 'M 1.9 3.2 L 5 9.4 L 8.1 3.2 M 5 9.4 L 5 15.4',
  Z: 'M 2.2 3.2 L 7.8 3.2 L 2.1 15.4 L 8 15.4',
  0: 'E 5 9.3 3 6.1 0 360 M 3.5 11.8 L 6.5 6.8',
  1: 'M 2.6 5.8 L 5.2 3.2 L 5.2 15.4 M 2.4 15.4 L 8 15.4',
  2: 'M 2.2 5.8 Q 2.6 3.2 5 3.2 Q 7.8 3.2 7.8 6 Q 7.8 7.8 6 10 L 2.2 15.4 L 8 15.4',
  3: 'M 2.4 3.2 L 7.6 3.2 L 4.6 8 Q 7.9 8 7.9 11.6 Q 7.9 15.4 4.8 15.4 Q 2.6 15.4 2 13.4',
  4: 'M 6.4 15.4 L 6.4 3.2 L 1.9 11.8 L 8.3 11.8',
  5: 'M 7.4 3.2 L 2.9 3.2 L 2.5 8.8 Q 3.4 7.8 5 7.8 Q 7.9 7.8 7.9 11.5 Q 7.9 15.4 4.8 15.4 Q 2.6 15.4 2.1 13.4',
  6: 'M 6.8 3.2 Q 2.2 6.4 2.2 11.6 E 5 11.7 2.8 3.7 0 360',
  7: 'M 2.1 3.2 L 7.9 3.2 L 4.2 15.4',
  8: 'E 5 6.2 2.5 3 0 360 E 5 12.3 2.9 3.1 0 360',
  9: 'E 5 6.9 2.8 3.7 0 360 M 7.8 7 Q 7.8 12.2 3.2 15.4',
  '.': 'E 5 14.8 0.5 0.5 0 360',
  ',': 'M 5.3 14.6 L 4.2 17.4',
  ':': 'E 5 14.4 0.4 0.4 0 360 E 5 8.6 0.4 0.4 0 360',
  ';': 'M 5.3 14.2 L 4.2 17 E 5 8.6 0.4 0.4 0 360',
  '-': 'M 2.4 10.8 L 7.6 10.8',
  _: 'M 1 17.6 L 9 17.6',
  '=': 'M 2.2 8.6 L 7.8 8.6 M 2.2 12.6 L 7.8 12.6',
  '+': 'M 5 7.4 L 5 14 M 2 10.7 L 8 10.7',
  '*': 'M 5 5 L 5 11.4 M 2.4 6.6 L 7.6 9.8 M 7.6 6.6 L 2.4 9.8',
  '~': 'M 1.8 11.4 Q 3.2 8.8 5 10.4 Q 6.8 12 8.2 9.4',
  '/': 'M 8 2 L 2 17.6',
  '\\': 'M 2 2 L 8 17.6',
  '|': 'M 5 1.4 L 5 18.6',
  '(': 'M 6.8 1.8 Q 3.4 5 3.4 9.8 Q 3.4 14.6 6.8 17.8',
  ')': 'M 3.2 1.8 Q 6.6 5 6.6 9.8 Q 6.6 14.6 3.2 17.8',
  '[': 'M 7 2 L 3.8 2 L 3.8 17.6 L 7 17.6',
  ']': 'M 3 2 L 6.2 2 L 6.2 17.6 L 3 17.6',
  '{': 'M 7 1.8 Q 5 1.8 5 4.4 L 5 7.2 Q 5 9.8 3 9.8 Q 5 9.8 5 12.4 L 5 15.2 Q 5 17.8 7 17.8',
  '}': 'M 3 1.8 Q 5 1.8 5 4.4 L 5 7.2 Q 5 9.8 7 9.8 Q 5 9.8 5 12.4 L 5 15.2 Q 5 17.8 3 17.8',
  '<': 'M 7.6 5.4 L 2.4 9.8 L 7.6 14.2',
  '>': 'M 2.4 5.4 L 7.6 9.8 L 2.4 14.2',
  "'": 'M 5 2.6 L 5 6',
  '"': 'M 3.4 2.6 L 3.4 6 M 6.6 2.6 L 6.6 6',
  '`': 'M 4 2.4 L 6 5.2',
  '^': 'M 2.4 7 L 5 3 L 7.6 7',
  '!': 'M 5 3 L 5 11 E 5 14.8 0.5 0.5 0 360',
  '?': 'M 2.4 5.4 Q 2.8 3.2 5 3.2 Q 7.7 3.2 7.7 5.8 Q 7.7 7.4 6.2 8.6 Q 5 9.6 5 11.2 E 5 14.8 0.5 0.5 0 360',
  '%': 'M 8 3 L 2 15.6 E 3.2 5.6 1.4 2.2 0 360 E 6.8 13 1.4 2.2 0 360',
  '#': 'M 3.8 3.2 L 2.8 15.4 M 7.2 3.2 L 6.2 15.4 M 1.6 7 L 8.6 7 M 1.4 11.6 L 8.4 11.6',
  $: 'M 7.6 5.8 Q 7 4 5 4 Q 2.3 4 2.3 6.5 Q 2.3 8.7 5 9.3 Q 7.8 9.9 7.8 12.1 Q 7.8 14.6 5 14.6 Q 2.8 14.6 2.2 12.7 M 5 1.8 L 5 16.8',
  '&': 'M 8.2 15.4 L 3 7.6 Q 1.8 3.2 4.8 3.2 Q 7.4 3.4 6.4 6.4 Q 5.8 7.8 3.4 9.4 Q 1.8 10.8 1.8 12.6 Q 1.8 15.4 4.4 15.4 Q 7.4 15.4 8.2 10',
  '@': 'E 5.6 10.4 1.7 2.6 0 360 M 7.3 7.8 L 7.3 12 Q 7.4 13.4 8.2 13 Q 9 12 8.8 8.6 Q 8.4 3.4 5.2 3.4 Q 1.2 3.4 1.2 10 Q 1.2 16.8 5.6 16.8 Q 7 16.8 7.8 16.2',
};

/** Every character the font draws. The space is glyph 0, and a filled cell follows the last. */
export const CHARACTERS = ` ${Object.keys(PATHS).join('')}`;
/** The glyph of a filled cell, such as the cursor's. */
export const BLOCK = CHARACTERS.length;
export const GLYPHS = CHARACTERS.length + 1;

const indices = new Map(Array.from(CHARACTERS, (character, index) => [character, index]));

/** The glyph of `character`, or the space's. */
export const glyphOf = (character: string) => indices.get(character) ?? 0;

const CURVE_STEPS = 5;
const ARC_STEPS = 16;

/** The paths flattened to line segments, `[x0, y0, x1, y1]`, and each glyph's first and end one. */
export function flatten() {
  const segments: number[][] = [];
  const ranges: number[][] = [];
  for (const character of [...CHARACTERS, '']) {
    const first = segments.length;
    const path = (PATHS[character] ?? '').split(' ').filter(Boolean);
    let x = 0;
    let y = 0;
    const line = (toX: number, toY: number) => {
      segments.push([x, y, toX, toY]);
      x = toX;
      y = toY;
    };
    let at = 0;
    const next = () => Number(path[at++]);
    while (at < path.length) {
      const command = path[at++];
      if (command === 'M') {
        x = next();
        y = next();
      } else if (command === 'L') {
        line(next(), next());
      } else if (command === 'Q') {
        const [fromX, fromY, bendX, bendY, toX, toY] = [x, y, next(), next(), next(), next()];
        for (let i = 1; i <= CURVE_STEPS; i++) {
          const t = i / CURVE_STEPS;
          const [a, b, c] = [(1 - t) ** 2, 2 * t * (1 - t), t * t];
          line(a * fromX + b * bendX + c * toX, a * fromY + b * bendY + c * toY);
        }
      } else {
        const [middleX, middleY, across, down, from, to] = [
          next(),
          next(),
          next(),
          next(),
          next(),
          next(),
        ];
        const steps = Math.ceil((ARC_STEPS * (to - from)) / 360);
        for (let i = 0; i <= steps; i++) {
          const angle = ((from + ((to - from) * i) / steps) * Math.PI) / 180;
          const toX = middleX + Math.cos(angle) * across;
          const toY = middleY + Math.sin(angle) * down;
          if (i > 0) line(toX, toY);
          x = toX;
          y = toY;
        }
      }
    }
    ranges.push([first, segments.length]);
  }
  return { segments, ranges };
}
