// The small things that give the land its scale, built from a few triangles each

import { d } from 'typegpu';

/** What a face is made of. The shader holds a colour for each. */
export const STUFF = {
  leaf: 0,
  cypress: 1,
  trunk: 2,
  wall: 3,
  roof: 4,
  window: 5,
  wool: 6,
  dark: 7,
  hull: 8,
  sail: 9,
  red: 10,
  lantern: 11,
  deck: 12,
} as const;

/** A corner: its place with the stuff in w, and its normal. */
export const Corner = d.struct({ place: d.vec4f, normal: d.vec4f });
type Point = readonly [number, number, number];

const sub = (a: Point, b: Point): Point => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a: Point, b: Point): Point => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const unit = (a: Point): Point => {
  const size = Math.hypot(...a) || 1;
  return [a[0] / size, a[1] / size, a[2] / size];
};

function builder() {
  const corners: { place: d.v4f; normal: d.v4f }[] = [];
  const face = (stuff: number, points: readonly Point[], normals?: readonly Point[]) => {
    const flat = unit(cross(sub(points[1]!, points[0]!), sub(points[2]!, points[0]!)));
    for (let i = 1; i + 1 < points.length; i++) {
      for (const k of [0, i, i + 1]) {
        corners.push({
          place: d.vec4f(...points[k]!, stuff),
          normal: d.vec4f(...(normals?.[k] ?? flat), 0),
        });
      }
    }
  };
  return {
    corners,
    face,
    /** A box from its lower centre, open below. */
    box(stuff: number, [x, y, z]: Point, [w, h, l]: Point) {
      const [a, b, c, e] = [x - w / 2, x + w / 2, z - l / 2, z + l / 2];
      const top = y + h;
      face(stuff, [
        [a, y, e],
        [b, y, e],
        [b, top, e],
        [a, top, e],
      ]);
      face(stuff, [
        [b, y, c],
        [a, y, c],
        [a, top, c],
        [b, top, c],
      ]);
      face(stuff, [
        [b, y, e],
        [b, y, c],
        [b, top, c],
        [b, top, e],
      ]);
      face(stuff, [
        [a, y, c],
        [a, y, e],
        [a, top, e],
        [a, top, c],
      ]);
      face(stuff, [
        [a, top, e],
        [b, top, e],
        [b, top, c],
        [a, top, c],
      ]);
    },
    /** A round of `sides` between two heights and radii. */
    drum(stuff: number, y: readonly [number, number], r: readonly [number, number], sides: number) {
      const lean = (r[0] - r[1]) / (y[1] - y[0]);
      for (let i = 0; i < sides; i++) {
        const [a, b] = [i, i + 1].map((k) => (k / sides) * Math.PI * 2) as [number, number];
        const at = (angle: number, end: 0 | 1): Point => [
          Math.cos(angle) * r[end],
          y[end],
          Math.sin(angle) * r[end],
        ];
        const out = (angle: number) => unit([Math.cos(angle), lean, Math.sin(angle)]);
        face(stuff, [at(b, 0), at(a, 0), at(a, 1), at(b, 1)], [out(b), out(a), out(a), out(b)]);
      }
    },
    /** A ball squashed to `size` around `at`. */
    ball(stuff: number, at: Point, size: Point, rings = 3, sides = 6) {
      const point = (i: number, j: number): Point => {
        const [a, b] = [(i / rings) * Math.PI, (j / sides) * Math.PI * 2];
        return [Math.sin(a) * Math.cos(b), Math.cos(a), Math.sin(a) * Math.sin(b)];
      };
      const put = (p: Point): Point => [
        at[0] + p[0] * size[0],
        at[1] + p[1] * size[1],
        at[2] + p[2] * size[2],
      ];
      for (let i = 0; i < rings; i++) {
        for (let j = 0; j < sides; j++) {
          const its = [point(i, j), point(i, j + 1), point(i + 1, j + 1), point(i + 1, j)];
          face(stuff, its.map(put), its);
        }
      }
    },
  };
}
type Builder = ReturnType<typeof builder>;

const tree = (b: Builder) => {
  b.box(STUFF.trunk, [0, 0, 0], [0.14, 0.4, 0.14]);
  b.ball(STUFF.leaf, [0, 0.72, 0], [0.46, 0.44, 0.46], 4, 7);
  b.ball(STUFF.leaf, [0.22, 0.52, 0.12], [0.3, 0.26, 0.3]);
};

const cypress = (b: Builder) => {
  b.drum(STUFF.cypress, [0.05, 0.45], [0.13, 0.2], 6);
  b.drum(STUFF.cypress, [0.45, 1.6], [0.2, 0], 6);
};

const house = (b: Builder) => {
  b.box(STUFF.wall, [0, -0.3, 0], [0.8, 0.85, 1.2]);
  const [w, l, eave, top] = [0.48, 0.68, 0.52, 0.92];
  b.face(STUFF.roof, [
    [w, eave, l],
    [w, eave, -l],
    [0, top, -l],
    [0, top, l],
  ]);
  b.face(STUFF.roof, [
    [-w, eave, -l],
    [-w, eave, l],
    [0, top, l],
    [0, top, -l],
  ]);
  b.face(STUFF.wall, [
    [-0.4, 0.5, 0.6],
    [0.4, 0.5, 0.6],
    [0, 0.86, 0.6],
  ]);
  b.face(STUFF.wall, [
    [0.4, 0.5, -0.6],
    [-0.4, 0.5, -0.6],
    [0, 0.86, -0.6],
  ]);
  b.box(STUFF.wall, [0.2, 0.55, 0.25], [0.14, 0.4, 0.14]);
  for (const side of [-1, 1]) {
    for (const z of [-0.34, 0.06, 0.4]) {
      const x = 0.41 * side;
      const near = 0.09 * side;
      b.face(STUFF.window, [
        [x, 0.14, z + near],
        [x, 0.14, z - near],
        [x, 0.38, z - near],
        [x, 0.38, z + near],
      ]);
    }
    const z = 0.61 * side;
    const near = 0.1 * side;
    b.face(STUFF.window, [
      [-near, 0.1, z],
      [near, 0.1, z],
      [near, 0.4, z],
      [-near, 0.4, z],
    ]);
  }
};

const sheep = (b: Builder) => {
  b.ball(STUFF.wool, [0, 0.5, 0], [0.34, 0.32, 0.5], 3, 6);
  b.ball(STUFF.dark, [0, 0.58, 0.55], [0.14, 0.17, 0.2], 2, 4);
  b.box(STUFF.dark, [0, 0, 0], [0.3, 0.3, 0.6]);
};

const boat = (b: Builder) => {
  const deck = 0.16;
  const rim: Point[] = [
    [0, deck + 0.06, 0.72],
    [0.2, deck, 0.25],
    [0.2, deck, -0.3],
    [0.13, deck, -0.55],
    [-0.13, deck, -0.55],
    [-0.2, deck, -0.3],
    [-0.2, deck, 0.25],
  ];
  const keel = rim.map(([x, , z]): Point => [x * 0.45, -0.08, z * 0.8]);
  for (let i = 0; i < rim.length; i++) {
    const j = (i + 1) % rim.length;
    b.face(STUFF.hull, [rim[i]!, keel[i]!, keel[j]!, rim[j]!]);
  }
  b.face(STUFF.deck, rim);
  b.box(STUFF.trunk, [0, deck, 0.08], [0.03, 1.12, 0.03]);
  const main: readonly [Point, Point, Point] = [
    [0.0, 0.3, 0.05],
    [0.09, 0.3, -0.58],
    [0, 1.24, 0.05],
  ];
  const jib: readonly [Point, Point, Point] = [
    [0, 0.24, 0.66],
    [0.07, 0.28, 0.13],
    [0, 1.02, 0.12],
  ];
  for (const [foot, back, peak] of [main, jib] as const) {
    b.face(STUFF.sail, [foot, back, peak]);
    b.face(STUFF.sail, [peak, back, foot]);
  }
};

/** How wide the lighthouse stands at a height. */
const girth = (y: number) => 0.22 - y * 0.075;

const lighthouse = (b: Builder) => {
  b.drum(STUFF.wall, [-0.4, 0.06], [0.34, 0.31], 16);
  for (let i = 0; i < 5; i++) {
    const [low, high] = [0.06 + i * 0.26, 0.06 + (i + 1) * 0.26];
    b.drum(i % 2 ? STUFF.red : STUFF.wall, [low, high], [girth(low), girth(high)], 16);
  }
  b.drum(STUFF.wall, [1.36, 1.42], [0.12, 0.2], 16);
  b.drum(STUFF.wall, [1.42, 1.46], [0.2, 0], 16);
  b.drum(STUFF.lantern, [1.44, 1.66], [0.1, 0.1], 10);
  b.drum(STUFF.red, [1.66, 1.88], [0.15, 0], 12);
};

/** Where the lantern shines, in the lighthouse's own units. */
export const LANTERN = 1.55;

const MODELS = { tree, cypress, house, sheep, boat, lighthouse };
export type Model = keyof typeof MODELS;

/** Every model's corners in one list, and where each one starts. */
export function buildModels() {
  const b = builder();
  const spans = {} as Record<Model, { first: number; count: number }>;
  for (const [name, model] of Object.entries(MODELS) as [Model, (b: Builder) => void][]) {
    const first = b.corners.length;
    model(b);
    spans[name] = { first, count: b.corners.length - first };
  }
  return { corners: b.corners, spans };
}
