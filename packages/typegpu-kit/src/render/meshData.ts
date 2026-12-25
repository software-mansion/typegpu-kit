import { vec3d } from 'wgpu-matrix';
import type { MeshData } from './meshPool.ts';

/**
 * Moves a mesh by a column-major matrix. Normals follow by the cofactors, which is the inverse
 * transpose without its division, and a mirror turns the triangles around to keep their front.
 */
export function move(
  mesh: Pick<MeshData, 'positions' | 'normals' | 'indices'>,
  m: ArrayLike<number>,
): { positions: Float32Array; normals: Float32Array; indices: Uint32Array } {
  const positions = Float32Array.from(mesh.positions);
  const normals = Float32Array.from(mesh.normals);
  const indices = Uint32Array.from(mesh.indices);
  const [a, b, c] = [0, 4, 8].map((at) => vec3d.create(m[at], m[at + 1], m[at + 2]));
  const [x, y, z] = [vec3d.cross(b, c), vec3d.cross(c, a), vec3d.cross(a, b)];
  const mirrored = vec3d.dot(a, x) < 0;

  for (let i = 0; i < positions.length; i += 3) {
    const [px, py, pz] = [positions[i], positions[i + 1], positions[i + 2]];
    const [nx, ny, nz] = [normals[i], normals[i + 1], normals[i + 2]];
    let square = 0;
    for (let r = 0; r < 3; r++) {
      const normal = x[r] * nx + y[r] * ny + z[r] * nz;
      positions[i + r] = a[r] * px + b[r] * py + c[r] * pz + m[12 + r];
      normals[i + r] = normal;
      square += normal * normal;
    }
    const scale = (mirrored ? -1 : 1) / (Math.sqrt(square) || 1);
    for (let r = 0; r < 3; r++) normals[i + r] *= scale;
  }
  if (mirrored) {
    for (let i = 0; i < indices.length; i += 3) {
      [indices[i + 1], indices[i + 2]] = [indices[i + 2], indices[i + 1]];
    }
  }
  return { positions, normals, indices };
}
