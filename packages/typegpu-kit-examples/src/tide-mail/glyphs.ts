// Letters as a finger writes them: strokes through points, in x-heights over the baseline

type Point = readonly [number, number];
interface Letter {
  readonly advance: number;
  readonly strokes: readonly (readonly Point[])[];
}

const letter = (advance: number, ...strokes: (readonly Point[])[]): Letter => ({
  advance,
  strokes,
});

/** The round of an a, d, g and q. */
const BOWL: readonly Point[] = [
  [0.84, 0.8],
  [0.52, 1],
  [0.14, 0.8],
  [0.04, 0.42],
  [0.22, 0.06],
  [0.5, 0.04],
  [0.76, 0.3],
  [0.85, 0.72],
];

// A point given twice turns a corner
const LETTERS: Readonly<Record<string, Letter>> = {
  a: letter(1.14, BOWL, [
    [0.88, 0.98],
    [0.85, 0.5],
    [0.9, 0.12],
    [1.04, 0.02],
  ]),
  b: letter(
    1.06,
    [
      [0.13, 1.75],
      [0.1, 1],
      [0.1, 0.04],
    ],
    [
      [0.1, 0.55],
      [0.3, 0.94],
      [0.62, 0.98],
      [0.86, 0.66],
      [0.82, 0.24],
      [0.5, 0],
      [0.12, 0.12],
    ],
  ),
  c: letter(0.96, [
    [0.8, 0.8],
    [0.52, 1],
    [0.16, 0.82],
    [0.04, 0.44],
    [0.2, 0.08],
    [0.52, 0],
    [0.84, 0.18],
  ]),
  d: letter(1.14, BOWL, [
    [0.9, 1.75],
    [0.86, 0.9],
    [0.88, 0.2],
    [1.03, 0.02],
  ]),
  e: letter(1, [
    [0.08, 0.5],
    [0.46, 0.53],
    [0.84, 0.64],
    [0.72, 0.92],
    [0.44, 1],
    [0.14, 0.8],
    [0.05, 0.42],
    [0.22, 0.07],
    [0.54, 0],
    [0.88, 0.2],
  ]),
  f: letter(
    0.72,
    [
      [0.74, 1.58],
      [0.52, 1.74],
      [0.32, 1.5],
      [0.3, 0.9],
      [0.3, 0],
    ],
    [
      [0.04, 0.98],
      [0.62, 1],
    ],
  ),
  g: letter(1.1, BOWL, [
    [0.88, 0.98],
    [0.86, 0.2],
    [0.78, -0.42],
    [0.5, -0.68],
    [0.12, -0.5],
  ]),
  h: letter(
    1.02,
    [
      [0.13, 1.75],
      [0.1, 0.9],
      [0.1, 0],
    ],
    [
      [0.1, 0.5],
      [0.34, 0.92],
      [0.64, 0.96],
      [0.8, 0.66],
      [0.82, 0.02],
    ],
  ),
  i: letter(
    0.46,
    [
      [0.14, 0.98],
      [0.12, 0.4],
      [0.18, 0.08],
      [0.32, 0.02],
    ],
    [
      [0.16, 1.46],
      [0.17, 1.44],
    ],
  ),
  j: letter(
    0.5,
    [
      [0.3, 0.98],
      [0.28, -0.3],
      [0.1, -0.66],
      [-0.16, -0.5],
    ],
    [
      [0.31, 1.46],
      [0.32, 1.44],
    ],
  ),
  k: letter(
    0.94,
    [
      [0.13, 1.75],
      [0.1, 0.9],
      [0.1, 0],
    ],
    [
      [0.76, 1],
      [0.42, 0.68],
      [0.16, 0.48],
      [0.16, 0.48],
      [0.46, 0.3],
      [0.84, 0],
    ],
  ),
  l: letter(0.5, [
    [0.14, 1.75],
    [0.11, 0.5],
    [0.19, 0.08],
    [0.36, 0.02],
  ]),
  m: letter(
    1.36,
    [
      [0.1, 1],
      [0.1, 0],
    ],
    [
      [0.1, 0.6],
      [0.3, 0.94],
      [0.52, 0.94],
      [0.62, 0.66],
      [0.62, 0.02],
    ],
    [
      [0.62, 0.6],
      [0.82, 0.94],
      [1.04, 0.94],
      [1.14, 0.66],
      [1.16, 0.02],
    ],
  ),
  n: letter(
    1.02,
    [
      [0.1, 1],
      [0.1, 0],
    ],
    [
      [0.1, 0.52],
      [0.34, 0.92],
      [0.62, 0.96],
      [0.78, 0.66],
      [0.8, 0.02],
    ],
  ),
  o: letter(1.08, [
    [0.52, 1],
    [0.16, 0.84],
    [0.04, 0.46],
    [0.2, 0.08],
    [0.5, 0],
    [0.82, 0.16],
    [0.94, 0.54],
    [0.8, 0.88],
    [0.5, 1],
  ]),
  p: letter(
    1.06,
    [
      [0.1, 1],
      [0.1, -0.68],
    ],
    [
      [0.1, 0.6],
      [0.34, 0.95],
      [0.66, 0.96],
      [0.88, 0.62],
      [0.8, 0.2],
      [0.48, 0],
      [0.12, 0.16],
    ],
  ),
  q: letter(1.12, BOWL, [
    [0.88, 0.98],
    [0.86, -0.68],
    [1.04, -0.52],
  ]),
  r: letter(
    0.74,
    [
      [0.1, 1],
      [0.1, 0],
    ],
    [
      [0.1, 0.5],
      [0.28, 0.86],
      [0.5, 0.98],
      [0.7, 0.9],
    ],
  ),
  s: letter(0.86, [
    [0.72, 0.84],
    [0.44, 1],
    [0.14, 0.86],
    [0.2, 0.6],
    [0.5, 0.48],
    [0.72, 0.28],
    [0.56, 0.04],
    [0.28, 0],
    [0.04, 0.16],
  ]),
  t: letter(
    0.76,
    [
      [0.34, 1.5],
      [0.32, 0.5],
      [0.42, 0.08],
      [0.66, 0.04],
    ],
    [
      [0.04, 1],
      [0.64, 1.02],
    ],
  ),
  u: letter(
    1.06,
    [
      [0.1, 1],
      [0.1, 0.36],
      [0.28, 0.02],
      [0.56, 0.06],
      [0.78, 0.4],
    ],
    [
      [0.82, 1],
      [0.81, 0.2],
      [0.96, 0.02],
    ],
  ),
  v: letter(0.9, [
    [0.04, 1],
    [0.41, 0.02],
    [0.41, 0.02],
    [0.8, 1],
  ]),
  w: letter(1.26, [
    [0.04, 1],
    [0.32, 0.02],
    [0.32, 0.02],
    [0.6, 0.82],
    [0.6, 0.82],
    [0.88, 0.02],
    [0.88, 0.02],
    [1.16, 1],
  ]),
  x: letter(
    0.86,
    [
      [0.06, 1],
      [0.74, 0],
    ],
    [
      [0.72, 1],
      [0.04, 0],
    ],
  ),
  y: letter(
    0.94,
    [
      [0.06, 1],
      [0.2, 0.5],
      [0.44, 0.16],
    ],
    [
      [0.86, 1],
      [0.5, 0.2],
      [0.16, -0.66],
    ],
  ),
  z: letter(0.86, [
    [0.08, 0.98],
    [0.74, 0.98],
    [0.74, 0.98],
    [0.06, 0.02],
    [0.06, 0.02],
    [0.78, 0.02],
  ]),
  '.': letter(0.36, [
    [0.12, 0.03],
    [0.13, 0.02],
  ]),
  ',': letter(0.36, [
    [0.16, 0.06],
    [0.04, -0.24],
  ]),
  '?': letter(
    0.86,
    [
      [0.08, 1.4],
      [0.36, 1.72],
      [0.72, 1.5],
      [0.62, 1.1],
      [0.36, 0.84],
      [0.36, 0.46],
    ],
    [
      [0.36, 0.03],
      [0.37, 0.02],
    ],
  ),
  '!': letter(
    0.4,
    [
      [0.16, 1.7],
      [0.13, 0.5],
    ],
    [
      [0.13, 0.03],
      [0.14, 0.02],
    ],
  ),
  "'": letter(0.3, [
    [0.12, 1.72],
    [0.08, 1.4],
  ]),
  ' ': letter(0.56),
};

/** Points each stretch between two of a letter's points is drawn through. */
const FINE = 6;

/** A point of the smooth curve through `b` and `c`, with `a` before them and `e` after. */
const curve = (a: number, b: number, c: number, e: number, t: number) =>
  0.5 *
  (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - e) * t * t + (3 * b - a - 3 * c + e) * t ** 3);

/** One stroke of the finger, through points on the beach in metres. */
export interface Stroke {
  readonly points: readonly Point[];
  readonly length: number;
}

const advanceOf = (line: string) =>
  [...line].reduce((sum, each) => sum + (LETTERS[each]?.advance ?? LETTERS[' ']!.advance), 0);

/** The width of the widest of a message's lines, in x-heights. */
export const widthOf = (message: string) => Math.max(...message.split('\n').map(advanceOf));

/** The strokes of a message, its lines broken at `\n`, with `at` its first baseline's start. */
export function write(message: string, at: Point, height: number, leading: number): Stroke[] {
  const strokes: Stroke[] = [];
  let seed = 1;
  /** A steady hand's small unevenness, the same each time. */
  const uneven = () => Math.sin((seed += 2.4)) * 0.5;
  message.split('\n').forEach((line, row) => {
    let pen = at[0];
    const base = at[1] - row * leading * height;
    for (const each of line) {
      const { advance, strokes: drawn } = LETTERS[each] ?? LETTERS[' ']!;
      const lift = uneven() * 0.09;
      const lean = 0.05 + uneven() * 0.05;
      const grown = 1 + uneven() * 0.06;
      for (const through of drawn) {
        const place = ([x, y]: Point): Point => [
          pen + (x + y * lean) * grown * height,
          base + (y * grown + lift) * height,
        ];
        const points: Point[] = [];
        for (let i = 0; i + 1 < through.length; i++) {
          const [a, b, c, e] = [i - 1, i, i + 1, i + 2].map(
            (k) => through[Math.min(Math.max(k, 0), through.length - 1)]!,
          ) as [Point, Point, Point, Point];
          for (let k = 0; k < FINE; k++) {
            const t = k / FINE;
            points.push(
              place([curve(a[0], b[0], c[0], e[0], t), curve(a[1], b[1], c[1], e[1], t)]),
            );
          }
        }
        points.push(place(through.at(-1)!));
        const length = points.reduce(
          (sum, p, i) =>
            sum + (i ? Math.hypot(p[0] - points[i - 1]![0], p[1] - points[i - 1]![1]) : 0),
          0,
        );
        strokes.push({ points, length });
      }
      pen += advance * height;
    }
  });
  return strokes;
}
