// The meshes of the icons, the phone and the plinth: outlines pushed out with a rounded rim

import { d, type TgpuRoot } from 'typegpu';
import { PHONE, PLINTH, FLOOR, THINGS, type V3 } from './stage.ts';

/** Points along each round corner, and rings across the rim. */
const ARC = 14;
const RIM = 5;
/** Corners fuller than a circle's, as a home screen's are. 2 is a circle. */
const FULL = 2.5;

export const Vertex = d.struct({ position: d.vec3f, thing: d.f32, normal: d.vec3f, rim: d.f32 });

/** Which row of `thing` the phone and its plinth use. */
export const PHONE_ROW = THINGS.length;
export const PLINTH_ROW = PHONE_ROW + 1;

interface Shell {
  readonly thing: number;
  readonly half: V3;
  readonly corner: number;
  /** Radius of the rim between the face and the side. */
  readonly rim: number;
  readonly full: number;
  /** Lies flat, its outline seen from above. */
  readonly flat?: boolean;
  readonly middle?: V3;
}

/** The outline's points and their normals, counter-clockwise from +x. */
function outlineOf(width: number, height: number, corner: number, full: number) {
  const points: [number, number, number, number][] = [];
  for (let quarter = 0; quarter < 4; quarter++) {
    const sx = quarter === 0 || quarter === 3 ? 1 : -1;
    const sy = quarter < 2 ? 1 : -1;
    for (let k = 0; k <= ARC; k++) {
      const along = quarter % 2 === 0 ? k / ARC : 1 - k / ARC;
      const angle = (along * Math.PI) / 2;
      const c = Math.cos(angle);
      const s = Math.sin(angle);
      const x = Math.max(c, 0) ** (2 / full);
      const y = Math.max(s, 0) ** (2 / full);
      let nx = x ** (full - 1);
      let ny = y ** (full - 1);
      const far = Math.hypot(nx, ny);
      nx /= far;
      ny /= far;
      points.push([
        sx * (width - corner + x * corner),
        sy * (height - corner + y * corner),
        sx * nx,
        sy * ny,
      ]);
    }
  }
  return points;
}

/** Builds the shells into one mesh and says where each one's indices lie. */
export function createShells(root: TgpuRoot) {
  const vertices: d.InferInput<typeof Vertex>[] = [];
  const indices: number[] = [];
  const parts: { first: number; count: number }[] = [];

  const add = ({ thing, half, corner, rim, full, flat = false, middle = [0, 0, 0] }: Shell) => {
    const first = indices.length;
    const [width, height, depth] = flat ? [half[0], half[2], half[1]] : half;
    const outline = outlineOf(width, height, corner, full);
    const base = vertices.length;
    const put = (x: number, y: number, z: number, n: V3, edge: number) => {
      // Lying flat, the face that looked along +z looks up
      const position: V3 = flat ? [x, z, -y] : [x, y, z];
      const normal: V3 = flat ? [n[0], n[2], -n[1]] : n;
      vertices.push({
        position: d.vec3f(
          position[0] + middle[0],
          position[1] + middle[1],
          position[2] + middle[2],
        ),
        thing,
        normal: d.vec3f(...normal),
        rim: edge,
      });
    };

    // Rings from the front face's edge round the rim to the back's
    const rings: { inset: number; z: number; out: number; front: number }[] = [];
    for (const side of [1, -1]) {
      for (let k = 0; k <= RIM; k++) {
        const angle = ((side === 1 ? k : RIM - k) / RIM) * (Math.PI / 2);
        rings.push({
          inset: rim * (1 - Math.sin(angle)),
          z: side * (depth - rim + rim * Math.cos(angle)),
          out: Math.sin(angle),
          front: side * Math.cos(angle),
        });
      }
    }
    for (const ring of rings) {
      for (const [x, y, nx, ny] of outline) {
        const n: V3 = [nx * ring.out, ny * ring.out, ring.front];
        put(x - nx * ring.inset, y - ny * ring.inset, ring.z, n, ring.out);
      }
    }
    const count = outline.length;
    for (let r = 0; r + 1 < rings.length; r++) {
      for (let k = 0; k < count; k++) {
        const a = base + r * count + k;
        const b = base + r * count + ((k + 1) % count);
        indices.push(a, a + count, b, b, a + count, b + count);
      }
    }
    for (const side of [1, -1] as const) {
      const start = base + (side === 1 ? 0 : (rings.length - 1) * count);
      const centre = vertices.length;
      put(0, 0, side * depth, [0, 0, side], 0);
      for (let k = 0; k < count; k++) {
        const a = start + k;
        const b = start + ((k + 1) % count);
        if (side === 1) indices.push(centre, a, b);
        else indices.push(centre, b, a);
      }
    }
    parts.push({ first, count: indices.length - first });
  };

  THINGS.forEach(({ kind, half, corner }, thing) => {
    const flat = kind === 'dock';
    add({
      thing,
      half,
      corner: flat ? 0.055 : corner >= half[0] ? corner : corner * 1.3,
      rim: flat ? 0.012 : kind === 'coin' ? 0.005 : 0.0105,
      full: corner >= half[0] ? 2 : FULL,
      flat,
    });
  });
  const [phoneX, phoneZ] = PHONE.half;
  add({
    thing: PHONE_ROW,
    half: [phoneX, PHONE.thick / 2, phoneZ],
    corner: PHONE.corner,
    rim: PHONE.rim,
    full: 2,
    flat: true,
    middle: [0, -PHONE.thick / 2, 0],
  });
  const tall = (-FLOOR - PHONE.thick) / 2;
  add({
    thing: PLINTH_ROW,
    half: [PLINTH.half[0], tall, PLINTH.half[1]],
    corner: PLINTH.corner,
    rim: 0.01,
    full: 2,
    flat: true,
    middle: [0, FLOOR + tall, 0],
  });

  return {
    vertices: root.createReadonly(d.arrayOf(Vertex, vertices.length), vertices),
    indices: root.createBuffer(d.arrayOf(d.u32, indices.length), indices).$usage('index'),
    parts,
    count: indices.length,
  };
}

export type Shells = ReturnType<typeof createShells>;
