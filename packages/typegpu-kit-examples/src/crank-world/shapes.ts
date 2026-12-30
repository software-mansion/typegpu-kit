// The meshes, lofted on the CPU: rings of points joined into skins, painted per vertex

import type { meshPool } from '@typegpu/kit';

export type Vec3 = readonly [x: number, y: number, z: number];
type Shape = meshPool.ModelData;

const TAU = Math.PI * 2;

/** Which side of the two colours a vertex is on: paper from 0.5 up, ink below it. */
type Paint = (point: Vec3, ring: number) => number;

/** Rings of the same number of points, joined in order. Consecutive skins meet in a crease. */
export type Skin = readonly (readonly Vec3[])[];

interface LoftOptions {
  readonly paint?: Paint | undefined;
  /** Adds an ink outline: the same skins inside out, which a kind's `deform` pushes outwards. */
  readonly outlined?: boolean | undefined;
}

const MATERIAL = {
  color: [1, 1, 1, 1],
  roughness: 1,
  metallic: 0,
  emission: [0, 0, 0],
  textures: {},
} as const;

const cross = (a: Vec3, b: Vec3): Vec3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const minus = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];

/**
 * Joins rings of points, each running round its axis from +x towards −z, and stacked so that the
 * outside lies to the right of a ring's direction going up. Normals average the faces around a
 * vertex within a skin.
 */
export function loft(skins: readonly Skin[], { paint, outlined }: LoftOptions = {}): Shape {
  const positions: number[] = [];
  const normals: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  for (const skin of skins) {
    const first = positions.length / 3;
    const around = skin[0]!.length;
    const sums = skin.flatMap((ring) => ring.map(() => [0, 0, 0] as [number, number, number]));
    const at = (row: number, k: number) => row * around + (k % around);

    for (let row = 0; row + 1 < skin.length; row++) {
      for (let k = 0; k < around; k++) {
        const corners = [at(row, k), at(row, k + 1), at(row + 1, k + 1), at(row + 1, k)] as const;
        const points = corners.map((i) => skin[Math.floor(i / around)]![i % around]!);
        const [a, b, c, e] = points as [Vec3, Vec3, Vec3, Vec3];
        const facing = cross(minus(c, a), minus(e, b));
        for (const corner of corners) {
          for (let axis = 0; axis < 3; axis++) sums[corner]![axis]! += facing[axis]!;
        }
        for (const [i, j, l] of [
          [0, 1, 2],
          [0, 2, 3],
        ] as const) {
          const [p, q, r] = [points[i]!, points[j]!, points[l]!];
          if (Math.hypot(...cross(minus(q, p), minus(r, p))) < 1e-12) continue;
          indices.push(first + corners[i], first + corners[j], first + corners[l]);
        }
      }
    }

    skin.forEach((ring, row) => {
      // A ring drawn together to a point has one normal
      const [p0, p1] = [ring[0]!, ring[Math.floor(around / 3)]!];
      const pole = Math.hypot(...minus(p0, p1)) < 1e-6;
      const joined = [0, 1, 2].map((axis) =>
        ring.reduce((sum, _, k) => sum + sums[at(row, k)]![axis]!, 0),
      ) as [number, number, number];
      ring.forEach((point, k) => {
        const normal = pole ? joined : sums[at(row, k)]!;
        const length = Math.hypot(...normal) || 1;
        positions.push(...point);
        normals.push(normal[0] / length, normal[1] / length, normal[2] / length);
        uvs.push(paint?.(point, row) ?? 1, 0);
      });
    });
  }

  const mesh = (hull: boolean) => ({
    positions: new Float32Array(positions),
    normals: new Float32Array(normals),
    uvs: new Float32Array(hull ? uvs.map((value, i) => (i % 2 ? 1 : value)) : uvs),
    indices: new Uint32Array(hull ? indices.toReversed() : indices),
    material: MATERIAL,
  });
  return { meshes: outlined ? [mesh(false), mesh(true)] : [mesh(false)], images: [] };
}

/** One ring of a turned shape, or of one whose radius changes with the angle. */
export const ring = (
  around: number,
  y: number,
  radius: number | ((angle: number) => number),
): Vec3[] =>
  Array.from({ length: around }, (_, k) => {
    const angle = (k / around) * TAU;
    const r = typeof radius === 'number' ? radius : radius(angle);
    return [r * Math.cos(angle), y, -r * Math.sin(angle)];
  });

/** Turns profiles of `[radius, y]` from the bottom up, each a skin of its own. */
export const turned = (
  around: number,
  profiles: readonly (readonly (readonly [radius: number, y: number])[])[],
): Skin[] => profiles.map((profile) => profile.map(([r, y]) => ring(around, y, r)));

/** Points of an arc in a profile, from one angle to another. */
export const arc = (
  steps: number,
  middle: readonly [number, number],
  radius: number,
  from: number,
  to: number,
): [number, number][] =>
  Array.from({ length: steps + 1 }, (_, k) => {
    const angle = from + ((to - from) * k) / steps;
    return [middle[0] + radius * Math.cos(angle), middle[1] + radius * Math.sin(angle)];
  });

/** A ball of radius 1. */
export const ball = (around = 28, rows = 16): Skin[] =>
  turned(around, [
    arc(rows, [0, 0], 1, -Math.PI / 2, Math.PI / 2).map(([r, y]) => [Math.max(r, 0), y]),
  ]);

/** A cylinder of radius 1 from y = 0 to 1, with rounded rims and the top `taper` as wide. */
export const post = (taper = 1, around = 20, rim = 0.1): Skin[] =>
  turned(around, [
    [
      [0, 0],
      ...arc(3, [1 - rim, rim], rim, -Math.PI / 2, 0),
      ...arc(3, [taper * (1 - rim), 1 - rim], rim * taper, 0, Math.PI / 2),
      [0, 1],
    ],
  ]);

/** A closed skin round a spine: elliptical rings at `spine`, from tail to nose along +z. */
export const body = (
  around: number,
  rows: number,
  section: (t: number) => { y: number; z: number; w: number; h: number },
): Skin[] => [
  Array.from({ length: rows + 1 }, (_, row) => {
    const { y, z, w, h } = section(row / rows);
    return Array.from({ length: around }, (_unused, k): Vec3 => {
      const angle = (k / around) * TAU;
      return [w * Math.cos(angle), y + h * Math.sin(angle), z];
    });
  }),
];

/** Distance to a rectangle of half-size `half` with corners of radius `corner`. */
const toRect = (x: number, z: number, half: readonly [number, number], corner: number) => {
  const qx = Math.abs(x) - half[0] + corner;
  const qz = Math.abs(z) - half[1] + corner;
  return Math.hypot(Math.max(qx, 0), Math.max(qz, 0)) + Math.min(Math.max(qx, qz), 0) - corner;
};

/** A rounded rectangle, seen from a point inside it. */
export interface Plate {
  readonly half: readonly [x: number, z: number];
  readonly corner: number;
  /** The rectangle's middle from the origin, along z. */
  readonly z: number;
}

/** A plate's outline `inset` from its edge, as a radius at each angle round the origin. */
export const outline =
  ({ half, corner, z }: Plate, inset: number) =>
  (angle: number) => {
    let near = 0;
    let far = 10;
    for (let i = 0; i < 40; i++) {
      const r = (near + far) / 2;
      const inside = toRect(r * Math.cos(angle), -r * Math.sin(angle) - z, half, corner) < -inset;
      if (inside) near = r;
      else far = r;
    }
    return near;
  };

/** A box of half-size 1 with softened edges. */
export const block = (round = 0.12): Skin[] => {
  const plate: Plate = { half: [1, 1], corner: round * 1.5, z: 0 };
  const rows = [
    ...arc(3, [round, -1 + round], round, Math.PI * 1.5, Math.PI).map(([r, y]) => [r, y] as const),
    ...arc(3, [round, 1 - round], round, Math.PI, Math.PI / 2).map(([r, y]) => [r, y] as const),
  ];
  return [
    [
      ring(40, -1, 0),
      ...rows.map(([inset, y]) => ring(40, y, outline(plate, inset))),
      ring(40, 1, 0),
    ],
  ];
};
