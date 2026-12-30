import { d } from 'typegpu';

/** A corner of a file's body: where it is, its normal, and which face it belongs to. */
export const Corner = d.struct({ at: d.vec3f, face: d.u32, normal: d.vec3f });
type CornerData = { at: d.v3f; face: number; normal: d.v3f };

export const FRONT = 0;
export const EDGE = 1;
export const BACK = 2;
/** The folder's flap, and the dog-ear of a page. */
export const FLAP = 3;
export const EAR = 4;
/** The papers in a folder. */
export const SHEETS = 5;

type Point = readonly [number, number];

/** A rounded rectangle's outline, counterclockwise, with its corners cut in `steps`. */
export function rounded(
  left: number,
  low: number,
  right: number,
  high: number,
  radius: number,
  steps = 5,
) {
  const points: Point[] = [];
  const middles = [
    [right - radius, high - radius],
    [left + radius, high - radius],
    [left + radius, low + radius],
    [right - radius, low + radius],
  ] as const;
  for (const [quarter, [x, y]] of middles.entries()) {
    for (let k = 0; k <= steps; k++) {
      const angle = ((quarter + k / steps) * Math.PI) / 2;
      points.push([x + Math.cos(angle) * radius, y + Math.sin(angle) * radius]);
    }
  }
  return points;
}

/** Extrudes an outline from `back` to `front`, fanned from its middle, leaning by `tilt`. */
export function slab(
  outline: readonly Point[],
  back: number,
  front: number,
  face = FRONT,
  tilt = 0,
) {
  const corners: CornerData[] = [];
  const low = Math.min(...outline.map(([, y]) => y));
  const place = ([x, y]: Point, z: number) => d.vec3f(x, y, z + (y - low) * tilt);
  const middle: Point = [
    outline.reduce((sum, [x]) => sum + x, 0) / outline.length,
    outline.reduce((sum, [, y]) => sum + y, 0) / outline.length,
  ];
  for (const [k, a] of outline.entries()) {
    const b = outline[(k + 1) % outline.length]!;
    const length = Math.hypot(b[0] - a[0], b[1] - a[1]);
    if (length < 1e-6) continue;
    const ahead = d.vec3f(0, 0, 1);
    const behind = d.vec3f(0, 0, -1);
    const side = d.vec3f((b[1] - a[1]) / length, -(b[0] - a[0]) / length, 0);
    for (const p of [middle, a, b]) corners.push({ at: place(p, front), face, normal: ahead });
    for (const p of [middle, b, a]) {
      corners.push({ at: place(p, back), face: BACK, normal: behind });
    }
    const quad = [
      place(a, front),
      place(a, back),
      place(b, front),
      place(b, front),
      place(a, back),
      place(b, back),
    ];
    for (const at of quad) corners.push({ at, face: EDGE, normal: side });
  }
  return corners;
}

/** The bodies files come in: a page with a dog-ear, a folder with a tab and flap, and a square. */
export function createShapes() {
  const ear = 0.34;
  const page = rounded(-0.66, -0.88, 0.66, 0.88, 0.09).flatMap((p, k): Point[] => {
    // The first quarter turn is the top right corner, cut off for the ear
    if (k === 0) return [[0.66, 0.88 - ear]];
    if (k <= 4) return [];
    if (k === 5) return [[0.66 - ear, 0.88]];
    return [p];
  });
  const fold: Point[] = [
    [0.66, 0.88 - ear],
    [0.66 - ear, 0.88],
    [0.66 - ear + 0.02, 0.88 - ear + 0.02],
  ];
  const plate: Point[] = [
    ...rounded(-0.9, -0.66, 0.9, 0.52, 0.1).slice(0, 6),
    [0.02, 0.52],
    [-0.12, 0.7],
    [-0.8, 0.7],
    [-0.88, 0.62],
    ...rounded(-0.9, -0.66, 0.9, 0.52, 0.1).slice(12),
  ];
  const shapes = [
    [...slab(page, -0.035, 0.035), ...slab(fold, 0.035, 0.075, EAR)],
    [
      ...slab(plate, -0.12, -0.06),
      ...slab(rounded(-0.78, -0.5, 0.78, 0.44, 0.04), -0.03, 0.02, SHEETS),
      ...slab(rounded(-0.92, -0.68, 0.92, 0.34, 0.12), 0.07, 0.13, FLAP, 0.06),
    ],
    slab(rounded(-0.8, -0.72, 0.8, 0.72, 0.12), -0.05, 0.05),
  ];
  const most = Math.max(...shapes.map((shape) => shape.length));
  // Shapes share one vertex count, the short ones padded with corners that draw nothing
  const blank: CornerData = { at: d.vec3f(0), face: FRONT, normal: d.vec3f(0, 0, 1) };
  const corners = shapes.flatMap((shape) => [
    ...shape,
    ...Array.from({ length: most - shape.length }, () => blank),
  ]);
  return { corners, most };
}
