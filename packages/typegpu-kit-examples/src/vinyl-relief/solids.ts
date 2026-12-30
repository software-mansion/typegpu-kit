// Small solids of flat faces, gathered on the CPU into one vertex list

import { d, type TgpuRoot } from 'typegpu';
import { vec3n } from 'wgpu-matrix';

type V3 = [number, number, number];

/** What a face is printed in. */
export const INKS = { ink: 0, paper: 1, red: 2 } as const;

export const SolidVertex = d.struct({
  position: d.vec3f,
  /** Which of `INKS`. */
  ink: d.f32,
  normal: d.vec3f,
  /** What moves it: the drawing's own numbering. */
  part: d.f32,
  /** Away from the middle of its solid, for an outline. */
  out: d.vec3f,
});

/** Gathers convex solids. Every solid is a stack of rings, each a polygon about the solid's axis. */
export function createSolids() {
  const vertices: d.Infer<typeof SolidVertex>[] = [];

  const add = (
    faces: readonly (readonly V3[])[],
    ink: number,
    part: number,
    away?: (corner: V3) => ArrayLike<number>,
  ) => {
    const corners = faces.flat();
    const middle: V3 = [0, 0, 0];
    for (const corner of corners) vec3n.addScaled(middle, corner, 1 / corners.length, middle);
    for (const face of faces) {
      for (let i = 1; i < face.length - 1; i++) {
        let [a, b, c] = [face[0]!, face[i]!, face[i + 1]!];
        const normal = vec3n.cross(vec3n.sub(b, a), vec3n.sub(c, a)) as V3;
        if (vec3n.length(normal) < 1e-12) continue;
        if (vec3n.dot(normal, vec3n.sub(a, middle)) < 0) {
          [b, c] = [c, b];
          vec3n.negate(normal, normal);
        }
        vec3n.normalize(normal, normal);
        for (const corner of [a, b, c]) {
          const out = vec3n.normalize(away?.(corner) ?? vec3n.sub(corner, middle));
          vertices.push({
            position: d.vec3f(...corner),
            ink,
            normal: d.vec3f(...normal),
            part,
            out: d.vec3f(out[0]!, out[1]!, out[2]!),
          });
        }
      }
    }
  };

  return {
    vertices,

    /** A box about `at`, its top scaled by `taper`. */
    box(at: V3, size: V3, ink: number, part = 0, taper: readonly [number, number] = [1, 1]) {
      const corner = (x: number, y: number, z: number): V3 => {
        const [wide, deep] = y > 0 ? taper : [1, 1];
        return [
          at[0] + (x * size[0] * wide) / 2,
          at[1] + (y * size[1]) / 2,
          at[2] + (z * size[2] * deep) / 2,
        ];
      };
      const sides = [
        [-1, -1],
        [1, -1],
        [1, 1],
        [-1, 1],
      ] as const;
      add(
        [
          sides.map(([x, z]) => corner(x, 1, z)),
          sides.map(([x, z]) => corner(x, -1, z)),
          ...sides.map(([x, z], i) => {
            const [u, w] = sides[(i + 1) % 4]!;
            return [corner(x, -1, z), corner(u, -1, w), corner(u, 1, w), corner(x, 1, z)];
          }),
        ],
        ink,
        part,
      );
    },

    /** Rings of `radius` strung from `from` to `to`: a limb, a cone or, with three or more, a ball. */
    lathe(from: V3, to: V3, radii: readonly number[], ink: number, part = 0, sides = 10) {
      const axis = vec3n.normalize(vec3n.sub(to, from));
      const side = vec3n.normalize(
        vec3n.cross(axis, Math.abs(axis[1]!) > 0.9 ? [1, 0, 0] : [0, 1, 0]),
      );
      const up = vec3n.cross(side, axis);
      const rings = radii.map((radius, k) => {
        const at = vec3n.lerp(from, to, k / (radii.length - 1));
        return Array.from({ length: sides }, (_, i): V3 => {
          const angle = (i / sides) * Math.PI * 2;
          const [c, s] = [Math.cos(angle) * radius, Math.sin(angle) * radius];
          return [0, 1, 2].map((n) => at[n]! + side[n]! * c + up[n]! * s) as V3;
        });
      });
      add(
        [
          rings[0]!,
          rings.at(-1)!,
          ...rings.slice(1).flatMap((ring, k) =>
            ring.map((corner, i) => {
              const next = (i + 1) % sides;
              return [rings[k]![i]!, rings[k]![next]!, ring[next]!, corner];
            }),
          ),
        ],
        ink,
        part,
        // From the axis, and off its ends
        (corner) => {
          const along = vec3n.dot(vec3n.sub(corner, from), axis);
          const end = along < 1e-6 ? -0.7 : along > vec3n.distance(from, to) - 1e-6 ? 0.7 : 0;
          const radial = vec3n.sub(corner, vec3n.addScaled(from, axis, along));
          return vec3n.addScaled(vec3n.normalize(radial), axis, end);
        },
      );
    },

    /** A ball, flattened or stretched along y by `tall`. */
    ball(at: V3, radius: number, ink: number, part = 0, tall = 1) {
      const rings = 6;
      const radii = Array.from({ length: rings + 1 }, (_, k) => {
        const y = (k / rings) * 2 - 1;
        return radius * Math.sqrt(Math.max(1 - y * y, 0.02));
      });
      const reach = radius * tall;
      this.lathe([at[0], at[1] - reach, at[2]], [at[0], at[1] + reach, at[2]], radii, ink, part);
    },

    /** Uploads the solids as a list of triangles. */
    upload: (root: TgpuRoot) =>
      root.createReadonly(d.arrayOf(SolidVertex, vertices.length), vertices),
  };
}

/** A solid's own coordinates for dots, along the two axes its face spans most, at 45 degrees. */
export const faceOf = (position: d.v3f, normal: d.v3f) => {
  'use gpu';
  const facing = d.vec3f(Math.abs(normal.x), Math.abs(normal.y), Math.abs(normal.z));
  let face = d.vec2f(position.xy);
  if (facing.y > facing.x && facing.y > facing.z) {
    face = d.vec2f(position.xz);
  } else if (facing.x > facing.z) {
    face = d.vec2f(position.zy);
  }
  return d.vec2f(face.x + face.y, face.y - face.x) * Math.SQRT1_2;
};
