// Small smooth toys modelled as distance fields and meshed once with surface nets

import { meshes } from '@typegpu/kit/geometry';
import { d, type TgpuRoot } from 'typegpu';

export type Field = (x: number, y: number, z: number) => number;

/** A field to mesh: its box, the edge of a mesh cell, and the id its vertices carry in `uv.x`. */
export interface Part {
  readonly field: Field;
  readonly low: readonly [number, number, number];
  readonly high: readonly [number, number, number];
  readonly cell: number;
  readonly id?: number;
}

export const ball =
  (x: number, y: number, z: number, r: number, sy = 1): Field =>
  (px, py, pz) =>
    (Math.hypot(px - x, (py - y) / sy, pz - z) - r) * Math.min(1, sy);

/** A capsule from `a` to `b` whose radius goes from `ra` to `rb`. */
export const limb =
  (
    a: readonly [number, number, number],
    b: readonly [number, number, number],
    ra: number,
    rb = ra,
  ): Field =>
  (x, y, z) => {
    const u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]] as const;
    const p = [x - a[0], y - a[1], z - a[2]] as const;
    const along = (p[0] * u[0] + p[1] * u[1] + p[2] * u[2]) / (u[0] ** 2 + u[1] ** 2 + u[2] ** 2);
    const t = Math.min(Math.max(along, 0), 1);
    return Math.hypot(p[0] - u[0] * t, p[1] - u[1] * t, p[2] - u[2] * t) - (ra + (rb - ra) * t);
  };

/** Joins fields, rounded over `k` where they meet. */
export const blend =
  (k: number, ...fields: readonly Field[]): Field =>
  (x, y, z) => {
    let near = Infinity;
    for (const field of fields) {
      const f = field(x, y, z);
      const h = Math.max(k - Math.abs(near - f), 0) / k;
      near = near === Infinity ? f : Math.min(near, f) - h * h * k * 0.25;
    }
    return near;
  };

export interface Net {
  readonly vertices: { position: d.v3f; normal: d.v3f; uv: d.v2f }[];
  readonly indices: number[];
}

/** The eight corners of a cell, and its twelve edges as pairs of them. */
const CORNERS = Array.from({ length: 8 }, (_, i) => [i & 1, (i >> 1) & 1, i >> 2] as const);
const EDGES = CORNERS.flatMap((_, i) => [1, 2, 4].filter((b) => !(i & b)).map((b) => [i, i | b]));

/** Adds the surface of a part to a net: a vertex per crossed cell and a quad per crossed edge. */
export function mesh({ field, low, high, cell, id = 0 }: Part, { vertices, indices }: Net) {
  const size = low.map((from, a) => Math.ceil((high[a]! - from) / cell) + 1) as [
    number,
    number,
    number,
  ];
  const [nx, ny, nz] = size;
  const at = (i: number, j: number, k: number) => i + nx * (j + ny * k);
  const values = new Float32Array(nx * ny * nz);
  for (let k = 0; k < nz; k++)
    for (let j = 0; j < ny; j++)
      for (let i = 0; i < nx; i++)
        values[at(i, j, k)] = field(low[0] + i * cell, low[1] + j * cell, low[2] + k * cell);

  const made = new Int32Array(values.length).fill(-1);
  for (let k = 0; k < nz - 1; k++)
    for (let j = 0; j < ny - 1; j++)
      for (let i = 0; i < nx - 1; i++) {
        const corners = CORNERS.map(([a, b, c]) => values[at(i + a, j + b, k + c)]!);
        const middle = [0, 0, 0];
        let crossed = 0;
        for (const [a = 0, b = 0] of EDGES) {
          const [from, to] = [corners[a]!, corners[b]!];
          if (from < 0 === to < 0) continue;
          const t = from / (from - to);
          for (let axis = 0; axis < 3; axis++) {
            const start = CORNERS[a]![axis]!;
            middle[axis]! += start + (CORNERS[b]![axis]! - start) * t;
          }
          crossed++;
        }
        if (!crossed) continue;
        const x = low[0] + (i + middle[0]! / crossed) * cell;
        const y = low[1] + (j + middle[1]! / crossed) * cell;
        const z = low[2] + (k + middle[2]! / crossed) * cell;
        const e = cell * 0.25;
        const slope = [
          field(x + e, y, z) - field(x - e, y, z),
          field(x, y + e, z) - field(x, y - e, z),
          field(x, y, z + e) - field(x, y, z - e),
        ] as const;
        const steep = Math.hypot(...slope) || 1;
        made[at(i, j, k)] = vertices.length;
        vertices.push({
          position: d.vec3f(x, y, z),
          normal: d.vec3f(slope[0] / steep, slope[1] / steep, slope[2] / steep),
          uv: d.vec2f(id, 0),
        });
      }

  const quad = (a: number, b: number, c: number, e: number, flip: boolean) => {
    if (Math.min(a, b, c, e) < 0) return;
    if (flip) indices.push(a, c, b, c, a, e);
    else indices.push(a, b, c, c, e, a);
  };
  for (let k = 1; k < nz - 1; k++)
    for (let j = 1; j < ny - 1; j++)
      for (let i = 1; i < nx - 1; i++) {
        const inside = values[at(i, j, k)]! < 0;
        const v = (x: number, y: number, z: number) => made[at(i - x, j - y, k - z)]!;
        if (inside !== values[at(i + 1, j, k)]! < 0)
          quad(v(0, 1, 1), v(0, 0, 1), v(0, 0, 0), v(0, 1, 0), !inside);
        if (inside !== values[at(i, j + 1, k)]! < 0)
          quad(v(1, 0, 1), v(1, 0, 0), v(0, 0, 0), v(0, 0, 1), !inside);
        if (inside !== values[at(i, j, k + 1)]! < 0)
          quad(v(1, 1, 0), v(0, 1, 0), v(0, 0, 0), v(1, 0, 0), !inside);
      }
}

/** Meshes parts into one shape for the pool. */
export function sculpt(root: TgpuRoot, parts: readonly Part[]) {
  const net: Net = { vertices: [], indices: [] };
  for (const part of parts) mesh(part, net);
  return shaped(root, net);
}

/** Uploads a net as a shape for the pool. */
export function shaped(root: TgpuRoot, net: Net): meshes.IndexedGeometry {
  const vertices = root.createReadonly(d.arrayOf(meshes.Vertex, net.vertices.length), net.vertices);
  const indices = root.createReadonly(d.arrayOf(d.u32, net.indices.length), net.indices);
  return {
    schema: meshes.Vertex,
    topology: 'triangle-list',
    vertexCount: net.vertices.length,
    vertexAt: (i) => {
      'use gpu';
      return meshes.Vertex(vertices.$[i]);
    },
    indexCount: net.indices.length,
    indexAt: (i) => {
      'use gpu';
      return indices.$[i];
    },
  };
}
