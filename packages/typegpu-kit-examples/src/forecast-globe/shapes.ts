import { d } from 'typegpu';
import { mat4, vec3, type Mat4 } from 'wgpu-matrix';

export type V3 = readonly [number, number, number];

/** A vertex of the model: `part` moves it, `uv` places dots on it, the rest is its material. */
export const ModelVertex = d.struct({
  position: d.vec3f,
  part: d.u32,
  normal: d.vec3f,
  /** Brightness in full light. */
  tone: d.f32,
  uv: d.vec2f,
  /** How much of `snow` lies on it when it faces up. */
  snow: d.f32,
  /** How much it glows by itself: 1 always, below 0 only by `lamps`. */
  glow: d.f32,
});
const STRIDE = 12;

export interface Material {
  readonly tone: number;
  readonly snow?: number;
  readonly glow?: number;
  /** Width of the line drawn round the silhouette. Default none. */
  readonly line?: number;
  /** Brightness of that line. Default 0, ink. */
  readonly lineTone?: number;
}

const identity = mat4.identity();
const UP = [0, 1, 0];

/** The outline's shell is drawn inside out, so only what sticks out past the shape shows. */
const lineOf = (material: Material): Material => ({
  tone: 0,
  glow: 1,
  ...(material.lineTone && { tone: material.lineTone }),
});

/** `list` from its end, which turns a face over. */
const backwards = <T>(list: readonly T[]) => list.map((_, i) => list[list.length - 1 - i]!);

/** Collects triangles, counter-clockwise from outside. */
export function createBuilder() {
  const floats: number[] = [];
  const parts: number[] = [];
  let part = 0;

  const push = (
    p: ArrayLike<number>,
    n: ArrayLike<number>,
    u: number,
    v: number,
    m: Material,
    tone = m.tone,
  ) => {
    floats.push(p[0]!, p[1]!, p[2]!, 0, n[0]!, n[1]!, n[2]!, tone, u, v, m.snow ?? 0, m.glow ?? 0);
    parts.push(part);
  };

  /** A flat polygon, with dots laid square to its horizontal edge. */
  const face = (points: readonly ArrayLike<number>[], material: Material) => {
    const normal = vec3.normalize(
      vec3.cross(vec3.sub(points[1]!, points[0]!), vec3.sub(points[2]!, points[0]!)),
    );
    const flat = Math.abs(normal[1]!) > 0.99;
    const across = flat ? vec3.create(1, 0, 0) : vec3.normalize(vec3.cross(UP, normal));
    const along = vec3.cross(normal, across);
    const corner = (i: number) => {
      const p = points[i]!;
      push(p, normal, vec3.dot(p, across), vec3.dot(p, along), material);
    };
    for (let i = 2; i < points.length; i++) [0, i - 1, i].forEach(corner);
  };

  /** A convex solid: corners, and faces as lists of corners. */
  const solid = (
    corners: readonly V3[],
    faces: readonly (readonly number[])[],
    material: Material | ((face: number) => Material),
    at: Mat4 = identity,
    line = typeof material === 'function' ? 0 : (material.line ?? 0),
  ) => {
    const placed = corners.map((corner) => vec3.transformMat4(corner, at));
    faces.forEach((list, i) => {
      face(
        list.map((c) => placed[c]!),
        typeof material === 'function' ? material(i) : material,
      );
    });
    if (line === 0) return;
    const grown = placed.map((corner) => vec3.clone(corner));
    for (const list of faces) {
      const [a, b, c] = list.map((k) => placed[k]!);
      const normal = vec3.normalize(vec3.cross(vec3.sub(b!, a!), vec3.sub(c!, a!)));
      for (const k of list) vec3.addScaled(grown[k]!, normal, line, grown[k]);
    }
    const shell = lineOf(typeof material === 'function' ? { tone: 0 } : material);
    for (const list of faces) face(backwards(list.map((c) => grown[c]!)), shell);
  };

  const box = (size: V3, material: Material, at: Mat4 = identity) => {
    const [x, y, z] = [size[0] / 2, size[1] / 2, size[2] / 2];
    solid(
      [
        [-x, -y, -z],
        [x, -y, -z],
        [x, y, -z],
        [-x, y, -z],
        [-x, -y, z],
        [x, -y, z],
        [x, y, z],
        [-x, y, z],
      ],
      [
        [4, 5, 6, 7],
        [1, 0, 3, 2],
        [5, 1, 2, 6],
        [0, 4, 7, 3],
        [7, 6, 2, 3],
        [0, 1, 5, 4],
      ],
      material,
      at,
    );
  };

  /** A grid of `at(u, v)` for u and v from 0 to 1, with smooth normals and an outline. */
  const surface = (
    columns: number,
    rows: number,
    sample: (
      u: number,
      v: number,
    ) => { p: ArrayLike<number>; n: ArrayLike<number>; uv: readonly [number, number] },
    material: Material,
    at: Mat4 = identity,
  ) => {
    const grid = Array.from({ length: (columns + 1) * (rows + 1) }, (_, i) => {
      const { p, n, uv } = sample(
        (i % (columns + 1)) / columns,
        Math.floor(i / (columns + 1)) / rows,
      );
      return {
        p: vec3.transformMat4(p, at),
        n: vec3.normalize(vec3.transformMat4Upper3x3(n, at)),
        uv,
      };
    });
    const line = material.line ?? 0;
    const shell = lineOf(material);
    for (let j = 0; j < rows; j++) {
      for (let i = 0; i < columns; i++) {
        const k = j * (columns + 1) + i;
        const quad = [k, k + 1, k + columns + 2, k, k + columns + 2, k + columns + 1];
        for (const c of quad) push(grid[c]!.p, grid[c]!.n, ...grid[c]!.uv, material);
        if (line === 0) continue;
        for (const c of backwards(quad)) {
          const { p, n, uv } = grid[c]!;
          push(vec3.addScaled(p, n, line), n, ...uv, shell);
        }
      }
    }
  };

  /** An ellipsoid as six bulged faces, so its dots pinch nowhere. */
  const ball = (radii: V3, material: Material, at: Mat4 = identity, detail = 8) => {
    const size = (radii[0] + radii[1] + radii[2]) / 3;
    for (let side = 0; side < 6; side++) {
      const axis = side >> 1;
      const sign = side & 1 ? -1 : 1;
      surface(
        detail,
        detail,
        (u, v) => {
          const s = (u - 0.5) * (Math.PI / 2);
          const t = (v - 0.5) * (Math.PI / 2);
          const n = [0, 0, 0];
          n[axis] = sign;
          n[(axis + 1) % 3] = Math.tan(s) * sign;
          n[(axis + 2) % 3] = Math.tan(t);
          vec3.normalize(n, n);
          const p = [n[0]! * radii[0], n[1]! * radii[1], n[2]! * radii[2]];
          const normal = [n[0]! / radii[0], n[1]! / radii[1], n[2]! / radii[2]];
          return { p, n: vec3.normalize(normal), uv: [s * size + side * 3.7, t * size] };
        },
        material,
        at,
      );
    }
  };

  /** A cone or a pipe along y from `low` at y = 0 to `high` at `height`, capped. */
  const cone = (
    low: number,
    high: number,
    height: number,
    material: Material,
    at: Mat4 = identity,
    sides = 16,
  ) => {
    const slope = (low - high) / height;
    const middle = Math.max(low, high) * 0.7;
    surface(
      sides,
      3,
      (u, v) => {
        const angle = -u * Math.PI * 2;
        const [c, s] = [Math.cos(angle), Math.sin(angle)];
        const r = low + (high - low) * v;
        return {
          p: [c * r, v * height, s * r],
          n: vec3.normalize([c, slope, s]),
          uv: [angle * middle, v * Math.hypot(height, low - high)],
        };
      },
      material,
      at,
    );
    const ring = (r: number, y: number) =>
      Array.from({ length: sides }, (_, i): V3 => {
        const angle = (-i / sides) * Math.PI * 2;
        return [Math.cos(angle) * r, y, Math.sin(angle) * r];
      }).map((p) => vec3.transformMat4(p, at));
    if (high > 0) face(ring(high, height), material);
    if (low > 0) face(backwards(ring(low, 0)), material);
  };

  return {
    face,
    solid,
    box,
    surface,
    ball,
    cone,
    /** Vertices so far. */
    get count() {
      return parts.length;
    },
    /** What is added from here on moves with part `index`. */
    into(index: number) {
      part = index;
    },
    /** The vertices as `ModelVertex` lays them out. */
    bytes() {
      const data = new Float32Array(floats);
      const ids = new Uint32Array(data.buffer);
      parts.forEach((id, i) => (ids[i * STRIDE + 3] = id));
      return data.buffer;
    },
    /** A corner's position, for rasterising heights. */
    positionOf(vertex: number): V3 {
      const at = vertex * STRIDE;
      return [floats[at]!, floats[at + 1]!, floats[at + 2]!];
    },
  };
}

export type Builder = ReturnType<typeof createBuilder>;

/** A rigid placement: a turn of `yaw` about y, after `pitch` about x and `roll` about z. */
export function place(x: number, y: number, z: number, yaw = 0, pitch = 0, roll = 0) {
  const at = mat4.translation([x, y, z]);
  mat4.rotateY(at, yaw, at);
  mat4.rotateX(at, pitch, at);
  return mat4.rotateZ(at, roll, at);
}
