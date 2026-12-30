// Turns a distance field into a mesh once, with naive surface nets: one vertex a cell the surface
// passes through, pulled onto it

import type { meshPool } from '@typegpu/kit';

export type Field = (x: number, y: number, z: number) => number;
export type Paint = (x: number, y: number, z: number) => readonly [number, number, number];

export interface Bounds {
  readonly low: readonly [number, number, number];
  readonly high: readonly [number, number, number];
}

const CORNERS = [0, 1, 2, 3, 4, 5, 6, 7].map((i) => [i & 1, (i >> 1) & 1, i >> 2] as const);
const EDGES = CORNERS.flatMap((_, a) =>
  [1, 2, 4].filter((bit) => (a & bit) === 0).map((bit) => [a, a | bit] as const),
);

/** Meshes `field` where it is zero inside `bounds`, in cells of `cell`, coloured by `paint`. */
export function sculpt(
  field: Field,
  bounds: Bounds,
  cell: number,
  paint: Paint,
): meshPool.MeshData {
  const { low, high } = bounds;
  const size = low.map((from, i) => Math.ceil((high[i]! - from) / cell) + 1) as [
    number,
    number,
    number,
  ];
  const [nx, ny, nz] = size;
  const at = (x: number, y: number, z: number) => (z * ny + y) * nx + x;
  const values = new Float32Array(nx * ny * nz);
  for (let z = 0; z < nz; z++) {
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++) {
        values[at(x, y, z)] = field(low[0] + x * cell, low[1] + y * cell, low[2] + z * cell);
      }
    }
  }

  const positions: number[] = [];
  const normals: number[] = [];
  const colors: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];
  const vertexOf = new Int32Array(values.length).fill(-1);
  const e = cell * 0.35;

  for (let z = 0; z < nz - 1; z++) {
    for (let y = 0; y < ny - 1; y++) {
      for (let x = 0; x < nx - 1; x++) {
        let crossings = 0;
        const sum = [0, 0, 0];
        for (const [a, b] of EDGES) {
          const [ax, ay, az] = CORNERS[a]!;
          const [bx, by, bz] = CORNERS[b]!;
          const from = values[at(x + ax, y + ay, z + az)]!;
          const to = values[at(x + bx, y + by, z + bz)]!;
          if (from < 0 === to < 0) continue;
          const t = from / (from - to);
          sum[0]! += ax + (bx - ax) * t;
          sum[1]! += ay + (by - ay) * t;
          sum[2]! += az + (bz - az) * t;
          crossings++;
        }
        if (crossings === 0) continue;
        const px = low[0] + (x + sum[0]! / crossings) * cell;
        const py = low[1] + (y + sum[1]! / crossings) * cell;
        const pz = low[2] + (z + sum[2]! / crossings) * cell;
        const gx = field(px + e, py, pz) - field(px - e, py, pz);
        const gy = field(px, py + e, pz) - field(px, py - e, pz);
        const gz = field(px, py, pz + e) - field(px, py, pz - e);
        const long = Math.hypot(gx, gy, gz) || 1;
        vertexOf[at(x, y, z)] = positions.length / 3;
        positions.push(px, py, pz);
        normals.push(gx / long, gy / long, gz / long);
        colors.push(...paint(px, py, pz), 1);
        uvs.push(0, 0);
      }
    }
  }

  // A quad for every grid edge the surface crosses, between the four cells around it
  const quad = (a: number, b: number, c: number, f: number, flip: boolean) => {
    if (a < 0 || b < 0 || c < 0 || f < 0) return;
    if (flip) indices.push(a, c, b, b, c, f);
    else indices.push(a, b, c, c, b, f);
  };
  for (let z = 1; z < nz - 1; z++) {
    for (let y = 1; y < ny - 1; y++) {
      for (let x = 1; x < nx - 1; x++) {
        const inside = values[at(x, y, z)]! < 0;
        const cellAt = (dx: number, dy: number, dz: number) =>
          vertexOf[at(x - dx, y - dy, z - dz)]!;
        if (inside !== values[at(x + 1, y, z)]! < 0) {
          quad(cellAt(0, 1, 1), cellAt(0, 0, 1), cellAt(0, 1, 0), cellAt(0, 0, 0), !inside);
        }
        if (inside !== values[at(x, y + 1, z)]! < 0) {
          quad(cellAt(1, 0, 1), cellAt(1, 0, 0), cellAt(0, 0, 1), cellAt(0, 0, 0), !inside);
        }
        if (inside !== values[at(x, y, z + 1)]! < 0) {
          quad(cellAt(1, 1, 0), cellAt(0, 1, 0), cellAt(1, 0, 0), cellAt(0, 0, 0), !inside);
        }
      }
    }
  }

  return {
    positions: new Float32Array(positions),
    normals: new Float32Array(normals),
    uvs: new Float32Array(uvs),
    colors: new Float32Array(colors),
    indices: new Uint32Array(indices),
    material: {
      color: [1, 1, 1, 1],
      roughness: 0.85,
      metallic: 0,
      emission: [0, 0, 0],
      textures: {},
    },
  };
}

/** Distance to a line from `a` to `b`, `ra` thick at one end and `rb` at the other. */
export function limb(
  x: number,
  y: number,
  z: number,
  a: readonly [number, number, number],
  b: readonly [number, number, number],
  ra: number,
  rb = ra,
): number {
  const [dx, dy, dz] = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
  const [px, py, pz] = [x - a[0], y - a[1], z - a[2]];
  const t = Math.min(Math.max((px * dx + py * dy + pz * dz) / (dx * dx + dy * dy + dz * dz), 0), 1);
  return Math.hypot(px - dx * t, py - dy * t, pz - dz * t) - ra - (rb - ra) * t;
}

/** About the distance to an ellipsoid. */
export function egg(
  x: number,
  y: number,
  z: number,
  c: readonly [number, number, number],
  r: readonly [number, number, number],
): number {
  const [px, py, pz] = [x - c[0], y - c[1], z - c[2]];
  const near = Math.hypot(px / r[0], py / r[1], pz / r[2]);
  const steep = Math.hypot(px / r[0] ** 2, py / r[1] ** 2, pz / r[2] ** 2);
  return steep < 1e-6 ? -Math.min(...r) : (near * (near - 1)) / steep;
}

/** Melts two distances into one, over `k`. */
export function melt(a: number, b: number, k: number): number {
  const h = Math.max(k - Math.abs(a - b), 0) / k;
  return Math.min(a, b) - h * h * k * 0.25;
}
