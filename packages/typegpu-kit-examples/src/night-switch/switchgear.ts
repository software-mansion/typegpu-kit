// The switch itself: a pill as big as a building with a track sunk into it, its plinth and
// lettering, and the ball that is the sun on one side and the moon on the other

import { KIND, MOVE, unit, type Builder, type V2, type V3 } from './builder.ts';

/** The ball's radius, and how far its centre travels to either side. */
export const BALL = 5;
export const TRAVEL = 5.6;
/** Height of the plinth, and of the ball's centre over the ground. */
export const PLINTH = 3;
const RIM = 6.45;
const HOLE = 5.35;
export const CENTRE = PLINTH + RIM - 0.25;
/** Depths of the pill's back, its front and the track's floor, along z. */
const BACK = -3.4;
const FRONT = 1.7;
const FLOOR = -2.9;
/** Where the ball's centre rides, resting against the track's floor. */
export const RIDE = FLOOR + BALL;
export const PLINTH_FRONT = 4.6;

/** Points round the pill's outline at `radius`, with outward normals and the way along it. */
function outline(radius: number, round = 28) {
  const points: { at: V2; out: V2; along: number }[] = [];
  let along = 0;
  const add = (at: V2, out: V2) => {
    const last = points.at(-1);
    // Measured along the middle of the rim, so every radius shares its coordinates
    if (last) along += Math.hypot(at[0] - last.at[0], at[1] - last.at[1]);
    points.push({ at, out, along });
  };
  for (const [centre, from] of [
    [TRAVEL, -Math.PI / 2],
    [-TRAVEL, Math.PI / 2],
  ] as const) {
    for (let i = 0; i <= round; i++) {
      const angle = from + (i / round) * Math.PI;
      const out: V2 = [Math.cos(angle), Math.sin(angle)];
      add([centre + out[0] * radius, out[1] * radius], out);
    }
  }
  add([...points[0]!.at], points[0]!.out);
  return points;
}

/** Points of a quarter turn of the pill's profile round `r` and `z`, with their normals. */
const arc = (steps: number, from: number, to: number, r: number, z: number, size: number) =>
  Array.from({ length: steps + 1 }, (_, i) => {
    const angle = from + ((to - from) * i) / steps;
    return {
      r: r + Math.cos(angle) * size,
      z: z + Math.sin(angle) * size,
      n: [Math.cos(angle), Math.sin(angle)] as V2,
    };
  });

function pill({ use, corner }: Builder) {
  use({ kind: KIND.body, tone: 0.95, move: MOVE.shake, pivot: [0, 0], seed: 0, lift: 0 });
  const bevel = 0.7;
  const lip = 0.35;
  const quarter = Math.PI / 2;
  // From the back, over the rim, down into the track
  const profile = [
    { r: RIM, z: BACK, n: [1, 0] as V2 },
    ...arc(6, 0, quarter, RIM - bevel, FRONT - bevel, bevel),
    ...arc(4, quarter, 2 * quarter, HOLE + lip, FRONT - lip, lip),
    { r: HOLE, z: FLOOR, n: [-1, 0] as V2 },
  ];
  const shape = outline(RIM - 0.5);
  let across = 0;
  for (let j = 0; j + 1 < profile.length; j++) {
    const a = profile[j]!;
    const b = profile[j + 1]!;
    const step = Math.hypot(b.r - a.r, b.z - a.z);
    for (let i = 0; i + 1 < shape.length; i++) {
      const put = (point: (typeof shape)[number], ring: typeof a, v: number) => {
        const middle = Math.sign(point.at[0]) * TRAVEL;
        const position: V3 = [
          middle + point.out[0] * ring.r,
          CENTRE + point.out[1] * ring.r,
          ring.z,
        ];
        const normal = unit([point.out[0] * ring.n[0], point.out[1] * ring.n[0], ring.n[1]]);
        // Outlined along its back edge, where it meets the sky
        corner(position, normal, [point.along, v], [v, 50, 100, 100]);
      };
      const [p, q] = [shape[i]!, shape[i + 1]!];
      put(p, a, across);
      put(q, a, across);
      put(q, b, across + step);
      put(p, a, across);
      put(q, b, across + step);
      put(p, b, across + step);
    }
    across += step;
  }

  use({ kind: KIND.track, tone: 0.9 });
  const floor = outline(HOLE + 0.02);
  for (let i = 0; i + 1 < floor.length; i++) {
    for (const [x, y] of [[0, 0] as V2, floor[i]!.at, floor[i + 1]!.at]) {
      corner([x, CENTRE + y, FLOOR], [0, 0, 1], [x, y]);
    }
  }
}

/** Letters as strokes on a grid 4 wide and 6 tall: the centre lines' ends. */
const STROKES: Readonly<Record<string, readonly (readonly [number, number, number, number])[]>> = {
  D: [
    [0, 0, 0, 6],
    [0, 6, 2.4, 6],
    [2.4, 6, 4, 4.4],
    [4, 4.4, 4, 1.6],
    [4, 1.6, 2.4, 0],
    [2.4, 0, 0, 0],
  ],
  A: [
    [0, 0, 0, 4.2],
    [0, 4.2, 1.8, 6],
    [1.8, 6, 2.2, 6],
    [2.2, 6, 4, 4.2],
    [4, 4.2, 4, 0],
    [0, 2.3, 4, 2.3],
  ],
  R: [
    [0, 0, 0, 6],
    [0, 6, 2.9, 6],
    [2.9, 6, 4, 4.9],
    [4, 4.9, 4, 3.8],
    [4, 3.8, 2.9, 2.7],
    [2.9, 2.7, 0, 2.7],
    [2, 2.7, 4, 0],
  ],
  K: [
    [0, 0, 0, 6],
    [0, 2.6, 4, 6],
    [1.3, 3.6, 4, 0],
  ],
  M: [
    [0, 0, 0, 6],
    [0, 6, 2.4, 2.6],
    [2.4, 2.6, 4.8, 6],
    [4.8, 6, 4.8, 0],
  ],
  O: [
    [0, 1.6, 0, 4.4],
    [0, 4.4, 1.6, 6],
    [1.6, 6, 2.6, 6],
    [2.6, 6, 4.2, 4.4],
    [4.2, 4.4, 4.2, 1.6],
    [4.2, 1.6, 2.6, 0],
    [2.6, 0, 1.6, 0],
    [1.6, 0, 0, 1.6],
  ],
  E: [
    [0, 0, 0, 6],
    [0, 6, 3.6, 6],
    [0, 3.1, 3, 3.1],
    [0, 0, 3.6, 0],
  ],
};
const WIDTHS: Readonly<Record<string, number>> = { M: 4.8, O: 4.2, E: 3.6, ' ': 2.6 };
const wide = (letter: string) => WIDTHS[letter] ?? 4;

/** Words in raised letters, centred on x = 0, standing on `y` against the plane `z`. */
function lettering(build: Builder, words: string, y: number, z: number, unitSize: number) {
  const { use, quad } = build;
  const stroke = 1.25;
  const gap = 2.3;
  const deep = 0.22;
  const total = [...words].reduce((sum, letter) => sum + wide(letter) + gap, -gap);
  let left = -total / 2;
  [...words].forEach((letter, index) => {
    use({ kind: KIND.letter, tone: 1, seed: index / words.length, move: MOVE.still });
    for (const [x0, y0, x1, y1] of STROKES[letter] ?? []) {
      const length = Math.hypot(x1 - x0, y1 - y0);
      const [dx, dy] = [(x1 - x0) / length, (y1 - y0) / length];
      const half = stroke / 2;
      // Reaches past its ends, so strokes meet in square corners
      const spill = Math.abs(dx * dy) > 0.01 ? half * 0.42 : half;
      const p = (along: number, side: number, out: number): V3 => [
        (left + x0 + dx * along - dy * side) * unitSize,
        y + (half + y0 + dy * along + dx * side) * unitSize,
        z + out,
      ];
      const [a, b] = [-spill, length + spill];
      quad([p(a, -half, deep), p(b, -half, deep), p(b, half, deep), p(a, half, deep)], {
        outlined: false,
      });
      quad([p(a, half, deep), p(b, half, deep), p(b, half, 0), p(a, half, 0)], { outlined: false });
      quad([p(b, -half, deep), p(a, -half, deep), p(a, -half, 0), p(b, -half, 0)], {
        outlined: false,
      });
      quad([p(b, half, deep), p(b, -half, deep), p(b, -half, 0), p(b, half, 0)], {
        outlined: false,
      });
      quad([p(a, -half, deep), p(a, half, deep), p(a, half, 0), p(a, -half, 0)], {
        outlined: false,
      });
    }
    left += wide(letter) + gap;
  });
}

function plinth(build: Builder) {
  const { use, box } = build;
  use({ kind: KIND.wall, tone: 1.2, move: MOVE.still, pivot: [0, 0], lift: 0, seed: 0.3 });
  const deep = PLINTH_FRONT * 2 - 1;
  box([0, -1, 0], [27.4, 1.35, deep + 2.4]);
  use({ kind: KIND.sign });
  box([0, 0.35, 0], [25.6, PLINTH - 0.7, deep]);
  use({ kind: KIND.wall });
  box([0, PLINTH - 0.35, 0], [26.4, 0.35, deep + 0.8]);
  lettering(build, 'DARK MODE', 0.62, deep / 2 + 0.02, 0.262);
}

/** A ball from a cube, each face an even grid of whole cells so the dots run on across its edges. */
function ball({ use, corner }: Builder) {
  use({ kind: KIND.knob, tone: 1, move: MOVE.roll, pivot: [0, 0], seed: 0, lift: 0 });
  const steps = 32;
  /** World units a face's coordinates span, a power of two so cells of every size fit it whole. */
  const span = 8;
  const faces: readonly (readonly [V3, V3, V3])[] = [
    [
      [0, 0, 1],
      [1, 0, 0],
      [0, 1, 0],
    ],
    [
      [0, 0, -1],
      [-1, 0, 0],
      [0, 1, 0],
    ],
    [
      [1, 0, 0],
      [0, 0, -1],
      [0, 1, 0],
    ],
    [
      [-1, 0, 0],
      [0, 0, 1],
      [0, 1, 0],
    ],
    [
      [0, 1, 0],
      [1, 0, 0],
      [0, 0, -1],
    ],
    [
      [0, -1, 0],
      [1, 0, 0],
      [0, 0, 1],
    ],
  ];
  for (const [out, right, up] of faces) {
    const put = (i: number, j: number) => {
      const a = Math.tan(((i / steps) * 2 - 1) * (Math.PI / 4));
      const b = Math.tan(((j / steps) * 2 - 1) * (Math.PI / 4));
      const [x, y, z] = [0, 1, 2].map((k) => out[k]! + right[k]! * a + up[k]! * b);
      const normal = unit([x!, y!, z!]);
      corner([normal[0] * BALL, normal[1] * BALL, normal[2] * BALL], normal, [
        (i / steps) * span,
        (j / steps) * span,
      ]);
    };
    for (let i = 0; i < steps; i++) {
      for (let j = 0; j < steps; j++) {
        for (const [x, y] of [
          [0, 0],
          [1, 0],
          [1, 1],
          [0, 0],
          [1, 1],
          [0, 1],
        ] as const) {
          put(i + x, j + y);
        }
      }
    }
  }
}

/** Adds the switch, its plinth and its lettering. */
export function buildSwitch(build: Builder) {
  plinth(build);
  pill(build);
}

/** Adds the ball, which casts no shadow: it is the light. */
export const buildBall = ball;
