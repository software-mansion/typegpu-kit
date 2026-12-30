// Toy shapes: a rounded outline given a depth and soft edges

import type { meshPool } from '@typegpu/kit';

type Vec2 = readonly [number, number];

/** Points round a convex polygon with its corners rounded, counter-clockwise, with normals. */
function rounded(corners: readonly Vec2[], radius: number) {
  const steps = Math.ceil(5 + radius * 16);
  const outline: { x: number; y: number; nx: number; ny: number }[] = [];
  for (const [i, [x, y]] of corners.entries()) {
    const [ax, ay] = corners.at(i - 1)!;
    const [bx, by] = corners[(i + 1) % corners.length];
    const la = Math.hypot(x - ax, y - ay);
    const lb = Math.hypot(bx - x, by - y);
    // Outward normals of the edges before and after the corner
    const before = [(y - ay) / la, -(x - ax) / la];
    const after = [(by - y) / lb, -(bx - x) / lb];
    const reach = radius / (1 + before[0] * after[0] + before[1] * after[1]);
    const cx = x - (before[0] + after[0]) * reach;
    const cy = y - (before[1] + after[1]) * reach;
    const from = Math.atan2(before[1], before[0]);
    let turn = Math.atan2(after[1], after[0]) - from;
    if (turn < 0) turn += Math.PI * 2;
    for (let s = 0; s <= steps; s++) {
      const angle = from + (turn * s) / steps;
      const nx = Math.cos(angle);
      const ny = Math.sin(angle);
      outline.push({ x: cx + nx * radius, y: cy + ny * radius, nx, ny });
    }
  }
  return outline;
}

/** Rows round a soft edge. */
const SOFT = 4;

/**
 * An outline pushed `depth` along z, centred on the origin, its corners rounded by `radius` and
 * its edges by `soft`, at most `radius`.
 */
export function slab(
  corners: readonly Vec2[],
  { depth, radius, soft }: { depth: number; radius: number; soft: number },
): meshPool.ModelData {
  const outline = rounded(corners, radius);
  const count = outline.length;
  const positions: number[] = [];
  const normals: number[] = [];
  const indices: number[] = [];

  // Rings from the front face's edge round to the back's
  for (const face of [1, -1]) {
    for (let k = 0; k <= SOFT; k++) {
      const row = face === 1 ? k : SOFT - k;
      const angle = (row / SOFT) * (Math.PI / 2);
      for (const { x, y, nx, ny } of outline) {
        const inset = soft * (1 - Math.sin(angle));
        const z = depth / 2 - soft * (1 - Math.cos(angle));
        positions.push(x - nx * inset, y - ny * inset, z * face);
        normals.push(nx * Math.sin(angle), ny * Math.sin(angle), Math.cos(angle) * face);
      }
    }
  }
  const rings = (SOFT + 1) * 2;
  for (let ring = 0; ring + 1 < rings; ring++) {
    for (let i = 0; i < count; i++) {
      const a = ring * count + i;
      const b = ring * count + ((i + 1) % count);
      indices.push(a, b + count, b, a, a + count, b + count);
    }
  }
  // The flat faces, as fans over the outer rings
  const back = (rings - 1) * count;
  for (let i = 1; i + 1 < count; i++) {
    indices.push(0, i, i + 1, back, back + i + 1, back + i);
  }

  return {
    images: [],
    meshes: [
      {
        positions: new Float32Array(positions),
        normals: new Float32Array(normals),
        uvs: new Float32Array((positions.length / 3) * 2),
        indices: new Uint32Array(indices),
        material: {
          color: [1, 1, 1, 1],
          roughness: 0.6,
          metallic: 0,
          emission: [0, 0, 0],
          textures: {},
        },
      },
    ],
  };
}

/** The corners of a box, by its half width and half height. */
export const box = (x: number, y: number): readonly Vec2[] => [
  [-x, -y],
  [x, -y],
  [x, y],
  [-x, y],
];
