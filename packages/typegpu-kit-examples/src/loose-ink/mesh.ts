import { BOUNDS, distanceAt, type Vec } from './form.ts';

/** Edge of the cells the form is meshed on, in world units. */
const CELL = 0.045;

/** Meshes the form with surface nets: a corner in each cell it crosses, a quad on each edge. */
export function mesh(): Float32Array {
  const { low, high } = BOUNDS;
  const [nx, ny, nz] = [0, 1, 2].map((k) => Math.ceil((high[k]! - low[k]!) / CELL) + 1) as [
    number,
    number,
    number,
  ];
  const at = (i: number, j: number, k: number) => i + nx * (j + ny * k);
  const field = new Float32Array(nx * ny * nz).fill(1);
  // Reads the field in blocks and skips those that the surface cannot reach
  const block = 4;
  const reach = block * CELL * 1.8;
  const middle = (block * CELL) / 2;
  for (let k = 0; k < nz; k += block)
    for (let j = 0; j < ny; j += block)
      for (let i = 0; i < nx; i += block) {
        const [x, y, z] = [low[0] + i * CELL, low[1] + j * CELL, low[2] + k * CELL];
        const centre = distanceAt(x + middle, y + middle, z + middle);
        const far = Math.abs(centre) > reach * 1.6;
        for (let c = k; c < Math.min(k + block, nz); c++)
          for (let b = j; b < Math.min(j + block, ny); b++)
            for (let a = i; a < Math.min(i + block, nx); a++)
              field[at(a, b, c)] = far
                ? centre
                : distanceAt(low[0] + a * CELL, low[1] + b * CELL, low[2] + c * CELL);
      }

  const corners = new Map<number, Vec>();
  const cornerOf = (i: number, j: number, k: number): Vec => {
    const key = at(i, j, k);
    const made = corners.get(key);
    if (made) return made;
    const sum = [0, 0, 0];
    let count = 0;
    for (let edge = 0; edge < 12; edge++) {
      const axis = edge >> 2;
      const from = [0, 0, 0];
      from[(axis + 1) % 3] = edge & 1;
      from[(axis + 2) % 3] = (edge >> 1) & 1;
      const to = [...from];
      to[axis] = 1;
      const a = field[at(i + from[0]!, j + from[1]!, k + from[2]!)]!;
      const b = field[at(i + to[0]!, j + to[1]!, k + to[2]!)]!;
      if (a < 0 === b < 0) continue;
      from[axis] = a / (a - b);
      for (const n of [0, 1, 2]) sum[n]! += from[n]!;
      count++;
    }
    const corner: Vec = [
      low[0] + (i + sum[0]! / count) * CELL,
      low[1] + (j + sum[1]! / count) * CELL,
      low[2] + (k + sum[2]! / count) * CELL,
    ];
    corners.set(key, corner);
    return corner;
  };

  const out: number[] = [];
  const strides = [1, nx, nx * ny];
  for (let k = 1; k < nz - 1; k++)
    for (let j = 1; j < ny - 1; j++)
      for (let i = 1; i < nx - 1; i++) {
        const here = field[at(i, j, k)]!;
        for (const axis of [0, 1, 2]) {
          if (here < 0 === field[at(i, j, k) + strides[axis]!]! < 0) continue;
          const u = [0, 0, 0];
          const v = [0, 0, 0];
          u[(axis + 1) % 3] = 1;
          v[(axis + 2) % 3] = 1;
          const quad = [
            cornerOf(i, j, k),
            cornerOf(i - u[0]!, j - u[1]!, k - u[2]!),
            cornerOf(i - u[0]! - v[0]!, j - u[1]! - v[1]!, k - u[2]! - v[2]!),
            cornerOf(i - v[0]!, j - v[1]!, k - v[2]!),
          ];
          for (const n of [0, 1, 2, 0, 2, 3]) out.push(...quad[n]!);
        }
      }
  return new Float32Array(out);
}

/** The area under each triangle and those before it. */
export function areasOf(triangles: Float32Array): Float64Array {
  const sums = new Float64Array(triangles.length / 9);
  let sum = 0;
  for (let t = 0; t < sums.length; t++) {
    const [ax, ay, az, bx, by, bz, cx, cy, cz] = triangles.subarray(
      t * 9,
      t * 9 + 9,
    ) as unknown as [number, number, number, number, number, number, number, number, number];
    const [ux, uy, uz] = [bx - ax, by - ay, bz - az];
    const [vx, vy, vz] = [cx - ax, cy - ay, cz - az];
    sum += Math.hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx) / 2;
    sums[t] = sum;
  }
  return sums;
}
