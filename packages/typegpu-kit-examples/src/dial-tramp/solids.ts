// The case's parts as meshes: a profile swept around a rounded rectangle, or around a circle

import type { meshPool } from '@typegpu/kit';

/** A point of a profile: how far out from the corners' middles, and how high. */
export type Step = readonly [out: number, y: number];

/** Points along a quarter or more of a round edge, from angle `from` to `to` in degrees. */
export const round = (out: number, y: number, r: number, from: number, to: number, count = 8) =>
  Array.from({ length: count + 1 }, (_, i): Step => {
    const angle = ((from + ((to - from) * i) / count) * Math.PI) / 180;
    return [out + Math.cos(angle) * r, y + Math.sin(angle) * r];
  });

/**
 * Sweeps `profile` around a rectangle whose corners' middles lie `w` and `d` apart, 0 and 0 for a
 * circle, and closes its last step with a flat cap when `cap` is set. The profile runs with the
 * solid on its left, seen with `out` to the right and y up.
 */
export function sweep(
  profile: readonly Step[],
  { w = 0, d = 0, turn = 96, cap = false } = {},
): meshPool.ModelData {
  const positions: number[] = [];
  const normals: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];
  const quarter = turn / 4;
  /** Each corner's fan of directions, so a corner's first direction repeats the last one's. */
  const rim = [0, 1, 2, 3]
    .map((corner) =>
      Array.from({ length: quarter + 1 }, (_, i) => {
        const angle = ((corner + i / quarter) * Math.PI) / 2;
        const right = corner === 0 || corner === 3 ? 1 : -1;
        const near = corner < 2 ? 1 : -1;
        return [Math.cos(angle), Math.sin(angle), (right * w) / 2, (near * d) / 2] as const;
      }),
    )
    .flat();

  const slope = (i: number): readonly [number, number] => {
    const a = profile[Math.max(i - 1, 0)]!;
    const b = profile[Math.min(i + 1, profile.length - 1)]!;
    const out = b[1] - a[1];
    const up = a[0] - b[0];
    const long = Math.hypot(out, up) || 1;
    return [out / long, up / long];
  };

  profile.forEach(([out, y], i) => {
    const [across, up] = slope(i);
    for (const [cos, sin, x, z] of rim) {
      positions.push(x + cos * out, y, z + sin * out);
      normals.push(cos * across, up, sin * across);
      uvs.push(0, 0);
    }
  });
  const ring = rim.length;
  for (let i = 0; i + 1 < profile.length; i++) {
    for (let k = 0; k < ring; k++) {
      const a = i * ring + k;
      const b = i * ring + ((k + 1) % ring);
      indices.push(a, a + ring, b, b, a + ring, b + ring);
    }
  }
  if (cap) {
    const [, y] = profile.at(-1)!;
    const first = (profile.length - 1) * ring;
    const start = positions.length / 3;
    for (let k = 0; k < ring; k++) {
      positions.push(positions[(first + k) * 3]!, y, positions[(first + k) * 3 + 2]!);
      normals.push(0, 1, 0);
      uvs.push(0, 0);
    }
    positions.push(0, y, 0);
    normals.push(0, 1, 0);
    uvs.push(0, 0);
    for (let k = 0; k < ring; k++) indices.push(start + ring, start + ((k + 1) % ring), start + k);
  }
  const mesh: meshPool.MeshData = {
    positions: new Float32Array(positions),
    normals: new Float32Array(normals),
    uvs: new Float32Array(uvs),
    indices: new Uint32Array(indices),
    material: {
      color: [1, 1, 1, 1],
      roughness: 0.4,
      metallic: 0,
      emission: [0, 0, 0],
      textures: {},
      doubleSided: true,
    },
  };
  return { meshes: [mesh], images: [] };
}
