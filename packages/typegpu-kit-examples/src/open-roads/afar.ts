// Models as they look from afar, with the detail gathered up that is finer than a pixel there

import type { meshPool } from '@typegpu/kit';
import type { d } from 'typegpu';

/** How fine the detail is that stays, in tiles, and how far from the eye that is about a pixel. */
const GRAIN = 0.03;
export const AFAR = 60;

type Painted = meshPool.MeshData<{ paint: d.U32 }>;

const three = (values: ArrayLike<number>, i: number) =>
  [0, 1, 2].map((axis) => values[i * 3 + axis]);

/**
 * Puts all corners of a mesh in the same cell of a grid where the middle of them is, and leaves out
 * the triangles that takes the area from.
 */
export function seenFromAfar(mesh: Painted): Painted {
  const { positions, normals, indices } = mesh;
  const paint = mesh.extra!.paint!;

  const gathered = new Map<string, { at: number[]; count: number }>();
  const cells = Array.from({ length: positions.length / 3 }, (_, i) => {
    const at = three(positions, i);
    const cell = at.map((v) => Math.round(v / GRAIN)).join();
    const held = gathered.get(cell) ?? { at: [0, 0, 0], count: 0 };
    gathered.set(cell, { at: held.at.map((v, axis) => v + at[axis]), count: held.count + 1 });
    return cell;
  });

  const corners: number[] = [];
  const numbers = new Map<string, number>();
  const numberOf = (i: number) => {
    const key = [cells[i], ...three(normals, i).map((v) => v.toFixed(1)), paint[i]].join();
    const known = numbers.get(key);
    if (known !== undefined) return known;
    numbers.set(key, corners.length);
    return corners.push(i) - 1;
  };
  const faces = new Set<string>();
  const kept: number[] = [];
  for (let t = 0; t < indices.length; t += 3) {
    const triangle = three(indices, t / 3);
    const around = triangle.map((i) => cells[i]);
    // The same three the other way round are the back of something thin
    const first = around.indexOf(around.reduce((a, b) => (a < b ? a : b)));
    const face = [...around.slice(first), ...around.slice(0, first)].join(' ');
    if (new Set(around).size < 3 || faces.has(face)) continue;
    faces.add(face);
    kept.push(...triangle.map(numberOf));
  }

  return {
    material: mesh.material,
    positions: Float32Array.from(
      corners.flatMap((i) => {
        const { at, count } = gathered.get(cells[i])!;
        return at.map((v) => v / count);
      }),
    ),
    normals: Float32Array.from(corners.flatMap((i) => three(normals, i))),
    uvs: new Float32Array(corners.length * 2),
    indices: Uint32Array.from(kept),
    extra: { paint: Uint32Array.from(corners, (i) => paint[i]) },
  };
}
