// The legends' font, in the manner of the rounded letters a router cuts into keycaps: each glyph is
// a few strokes of one width, so its distance field is exact and stays sharp at any size

/**
 * The glyphs in strokes, split at `;`. A stroke is points `x y` split at `,`, or an arc
 * `@ x y rx ry from to` in degrees. Letters are 4 wide and 6 high, up being +y, and symbols may
 * reach to -1.4 and 5.4 across and -0.4 and 6.4 up, the edges of a cap's top.
 */
const STROKES = {
  A: '0 0,2 6,4 0;.65 2,3.35 2',
  B: '0 0,0 6,2.4 6;@2.4 4.6 1.4 1.4 90 -90;0 3.2,2.4 3.2;@2.4 1.6 1.6 1.6 90 -90;0 0,2.4 0',
  C: '@2 4 2 2 25 180;0 4,0 2;@2 2 2 2 180 335',
  D: '1.4 0,0 0,0 6,1.4 6;@1.4 3.4 2.6 2.6 90 0;4 3.4,4 2.6;@1.4 2.6 2.6 2.6 0 -90',
  E: '4 6,0 6,0 0,4 0;0 3,3.2 3',
  F: '4 6,0 6,0 0;0 3,3.2 3',
  G: '@2 4 2 2 25 180;0 4,0 2;@2 2 2 2 180 360;4 2,4 2.9,2.4 2.9',
  H: '0 0,0 6;4 0,4 6;0 3,4 3',
  I: '1 0,3 0;1 6,3 6;2 0,2 6',
  J: '3.5 6,3.5 1.8;@1.7 1.8 1.8 1.8 0 -170',
  K: '0 0,0 6;4 6,0 2.2;1.4 3.5,4 0',
  L: '0 6,0 0,3.8 0',
  M: '-.3 0,-.3 6,2 2,4.3 6,4.3 0',
  N: '0 0,0 6,4 0,4 6',
  O: '@2 4 2 2 0 180;0 4,0 2;@2 2 2 2 180 360;4 2,4 4',
  P: '0 0,0 6,2.3 6;@2.3 4.4 1.6 1.6 90 -90;2.3 2.8,0 2.8',
  Q: '@2 4 2 2 0 180;0 4,0 2;@2 2 2 2 180 360;4 2,4 4;2.5 1.6,4.3 -.3',
  R: '0 0,0 6,2.3 6;@2.3 4.4 1.6 1.6 90 -90;2.3 2.8,0 2.8;2 2.8,4 0',
  S: '@2 4.5 1.9 1.5 25 270;@2 1.5 2 1.5 90 -155',
  T: '-.1 6,4.1 6;2 6,2 0',
  U: '0 6,0 2;@2 2 2 2 180 360;4 2,4 6',
  V: '0 6,2 0,4 6',
  W: '-.4 6,.9 0,2 4.2,3.1 0,4.4 6',
  X: '0 0,4 6;0 6,4 0',
  Y: '0 6,2 3,4 6;2 3,2 0',
  Z: '0 6,4 6,0 0,4 0',
  0: '@2 4 1.9 2 0 180;.1 4,.1 2;@2 2 1.9 2 180 360;3.9 2,3.9 4;1.4 2.1,2.6 3.9',
  1: '.9 4.8,2.2 6,2.2 0',
  2: '@2 4.2 1.9 1.8 165 -30;3.65 3.3,0 0,4 0',
  3: '@1.9 4.5 1.7 1.5 150 -90;@1.9 1.5 2 1.5 90 -150',
  4: '3 0,3 6,0 1.9,4.2 1.9',
  5: '3.7 6,.5 6,.3 3.2;@1.9 2 2 2 142 -150',
  6: '@2 2 2 2 0 360;3.2 6,.25 2.9',
  7: '0 6,4 6,1.5 0',
  8: '@2 4.5 1.6 1.5 0 360;@2 1.5 2 1.5 0 360',
  9: '@2 4 2 2 0 360;.8 0,3.75 3.1',
  '-': '-.2 3,4.2 3',
  _: '-1.1 -.2,5.1 -.2',
  '‾': '-1.1 6.2,5.1 6.2',
  '=': '0 4,4 4;0 2,4 2',
  '+': '-.2 3,4.2 3;2 .8,2 5.2',
  '/': '-1 -.2,5 6.2',
  '\\': '-1 6.2,5 -.2',
  '|': '2 -.3,2 6.3',
  '[': '1.6 6.3,-1 6.3,-1 -.3,1.6 -.3',
  ']': '2.4 6.3,5 6.3,5 -.3,2.4 -.3',
  '(': '@5.6 3 5.2 5.2 140 220',
  ')': '@-1.6 3 5.2 5.2 40 -40',
  '<': '4 6,0 3,4 0',
  '>': '0 6,4 3,0 0',
  '^': '-.4 3.4,2 6.2,4.4 3.4',
  v: '-.4 2.6,2 -.2,4.4 2.6',
  ',': '2.2 .9,1.2 -.4',
  '.': '2 .1,2 0',
  "'": '2 6.2,2 4.5',
  '"': '.9 6.2,.9 4.5;3.1 6.2,3.1 4.5',
  '`': '1.2 6.2,2.6 4.7',
  ':': '2 4.4,2 4.3;2 1.4,2 1.3',
  ';': '2.2 4.4,2.2 4.3;2.2 1.6,1.2 0',
  '!': '2 6.2,2 2.1;2 .1,2 0',
  '?': '@2 4.4 1.8 1.8 165 -60;2.9 2.84,2 2.4,2 1.7;2 .1,2 0',
  '*': '2 6,2 2.6;.5 5.2,3.5 3.4;.5 3.4,3.5 5.2',
  '#': '.6 0,1.3 6;2.7 0,3.4 6;-.4 4.1,4.6 4.1;-.6 1.9,4.4 1.9',
  '%': '0 0,4 6;@.6 5 1.1 1.1 0 360;@3.4 1 1.1 1.1 0 360',
  '&': '4.2 0,.9 4.1;@1.9 4.8 1.2 1.2 215 -55;2.6 3.8,.6 2.6;@1.7 1.5 1.7 1.5 130 340;3.3 1,4.3 2.6',
  '~': '-.6 2.5,.5 3.6,1.6 3.4,2.6 2.6,3.7 2.5,4.6 3.5',
  '┌': '-1 -.3,-1 6.3,5 6.3',
  '┐': '-1 6.3,5 6.3,5 -.3',
  '└': '-1 6.3,-1 -.3,5 -.3',
  '┘': '-1 -.3,5 -.3,5 6.3',
  '▏': '-1.1 -.3,-1.1 6.3',
  '▕': '5.1 -.3,5.1 6.3',
  '←': '4.8 3,-.8 3;1.2 5,-.8 3,1.2 1',
  '→': '-.8 3,4.8 3;2.8 5,4.8 3,2.8 1',
  '↑': '2 0,2 6;0 4,2 6,4 4',
  '↓': '2 6,2 0;0 2,2 0,4 2',
  '⇧': '2 6.1,-.5 3.2,.9 3.2,.9 .1,3.1 .1,3.1 3.2,4.5 3.2,2 6.1',
  '⇪': '2 6.3,-.4 3.7,.9 3.7,.9 1.9,3.1 1.9,3.1 3.7,4.4 3.7,2 6.3;.9 .3,3.1 .3',
  '⇥': '-1 3,3.8 3;2 4.7,3.8 3,2 1.3;5 5,5 1',
  '⏎': '4.8 5.6,4.8 2,-.8 2;1.1 3.9,-.8 2,1.1 .1',
  '⎋': '.3 4.2,-1.2 4.2,-1.2 1.8,.3 1.8;-1.2 3,.1 3;@2 3.6 .8 .6 25 270;@2 2.4 .8 .6 90 -155;@4.5 3.3 .9 .9 40 180;3.6 3.3,3.6 2.7;@4.5 2.7 .9 .9 180 320',
  '⌥': '-.8 5.4,1.1 5.4,2.9 .6,4.8 .6;2.9 5.4,4.8 5.4',
  '≡': '0 5,4 5;0 3,4 3;0 1,4 1',
} as const;

export type Legend = keyof typeof STROKES;
export const LEGENDS = Object.keys(STROKES) as Legend[];
/** The first of the legends that only the ordinary keyboard's own keys wear. */
export const OWN = LEGENDS.indexOf('⇧');
export const legendOf = (name: Legend) => LEGENDS.indexOf(name);

/** Segments an arc of a full turn is cut into. */
const TURN = 28;
/** Units of a letter's height that span a cap's top from its middle to its edge. */
const HALF = 3.45;

/** One glyph's segments as `x0 y0 x1 y1`, from -1 to 1 across a cap's top, +y up. */
function segmentsOf(glyph: string) {
  const segments: [number, number, number, number][] = [];
  for (const stroke of glyph.split(';')) {
    let points: number[][];
    if (stroke.startsWith('@')) {
      const [x, y, rx, ry, from, to] = stroke.slice(1).trim().split(' ').map(Number) as number[];
      const steps = Math.max(3, Math.ceil((Math.abs(to! - from!) / 360) * TURN));
      points = Array.from({ length: steps + 1 }, (_, i) => {
        const angle = ((from! + ((to! - from!) * i) / steps) * Math.PI) / 180;
        return [x! + rx! * Math.cos(angle), y! + ry! * Math.sin(angle)];
      });
    } else {
      points = stroke.split(',').map((point) => point.trim().split(' ').map(Number));
    }
    for (let i = 1; i < points.length; i++) {
      const [a, b] = [points[i - 1]!, points[i]!];
      segments.push([
        (a[0]! - 2) / HALF,
        (a[1]! - 3) / HALF,
        (b[0]! - 2) / HALF,
        (b[1]! - 3) / HALF,
      ]);
    }
  }
  return segments;
}

/** Every glyph's segments in one list, and where each glyph's begin and end in it. */
export function strokes() {
  const segments: [number, number, number, number][] = [];
  const spans: [number, number][] = [];
  for (const legend of LEGENDS) {
    const own = segmentsOf(STROKES[legend]);
    spans.push([segments.length, segments.length + own.length]);
    segments.push(...own);
  }
  return { segments, spans };
}
