// The inhabitants' meshes, lofted once and shared by every figure

import type { meshPool } from '@typegpu/kit';
import { mix, smooth } from './rig.ts';
import { arc, ball, block, body, loft, post, turned, type Skin, type Vec3 } from './shapes.ts';

const TAU = Math.PI * 2;
/** Which side of the two colours a part is on. */
export const INK = 0;
export const PAPER = 1;

/** Dents a ball into wool or cloud. */
const lumps = ([x, y, z]: Vec3): Vec3 => {
  const r = 1 + 0.09 * Math.sin(x * 9) * Math.sin(y * 8 + 1) * Math.sin(z * 9 + 2);
  return [x * r, y * r, z * r];
};
const bent = (skins: readonly Skin[], by: (point: Vec3) => Vec3): Skin[] =>
  skins.map((skin) => skin.map((ring) => ring.map(by)));

/** Paints bands of ink up a tower, `count` of each. */
const stripes = (count: number) => (point: Vec3) =>
  Math.sin(point[1] * TAU * count) > 0 ? INK : PAPER;

/** Half the whale's width and height and the lift of its middle at `t` from the tail to the nose. */
const whaleAt = (t: number) => {
  const head = Math.sqrt(Math.max(1 - Math.max((t - 0.62) / 0.38, 0) ** 2.6, 0));
  const tail = smooth(-0.05, 0.62, t);
  const thick = 0.045 + 0.375 * tail ** 1.35;
  return {
    y: mix(0.16, 0, tail) - 0.04 * smooth(0.7, 1, t),
    z: mix(-1.15, 1, t),
    w: thick * head * 0.98,
    h: (thick * 0.92 + 0.01) * head,
  };
};
const whalePaint = ([x, y, z]: Vec3) => {
  const jaw = 0.0 - 0.12 * smooth(0.6, -0.9, z) + 0.05 * smooth(0.55, 1, z);
  // Furrows along the throat
  const furrow = z > -0.15 && y < jaw - 0.05 ? 0.3 * Math.sin(Math.atan2(x, -y) * 15) : 0.2;
  return y < jaw ? 0.55 + furrow : 0.1;
};

/** A leaf-shaped plate in xz, reaching from the origin to z = 1. */
const leaf = (width: number, thick: number) =>
  body(14, 10, (t) => ({
    y: 0,
    z: t,
    w: Math.max(width * Math.sin(Math.PI * Math.min(t * 0.92 + 0.08, 1)) ** 0.8, 0),
    h: thick * (1 - t * 0.7),
  }));

/** Adds the shapes to the pool. */
export function createShapes(pool: meshPool.MeshPool) {
  const add = (skins: readonly Skin[], paint?: (point: Vec3, ring: number) => number) =>
    pool.add(loft(skins, { paint, outlined: true }));
  const gable = bent(block(), ([x, y, z]) => [x * (1.14 - (y + 1) * 0.55), (y + 1) / 2, z * 1.14]);
  return {
    ball: add(ball()),
    wool: add(bent(ball(30, 18), lumps)),
    post: add(post()),
    tower: add(
      turned(28, [
        Array.from({ length: 73 }, (_, k): [number, number] => {
          const t = k / 72;
          return [mix(1, 0.62, t ** 0.8), t];
        }),
      ]),
      stripes(3),
    ),
    cone: add(
      turned(24, [
        [
          [0, 0],
          [1, 0],
          [0.96, 0.05],
          [0.06, 0.97],
          [0, 1],
        ],
      ]),
    ),
    // Three skirts of ink with paper hems, on a paper trunk
    pine: add(
      turned(14, [
        [
          [0, 0],
          [0.13, 0],
          [0.13, 0.5],
        ],
        ...[
          [0.46, 0.62, 0.58],
          [0.85, 0.5, 0.54],
          [1.2, 0.36, 0.55],
        ].map(([y, r, h]): [number, number][] => [
          [0, y! + 0.04],
          [r!, y!],
          [r! * 0.9, y! + 0.09],
          [r! * 0.86, y! + 0.1],
          [0, y! + h!],
        ]),
      ]),
      ([x, y, z], row) => (y < 0.45 || (row > 0 && row < 3 && x * x + z * z > 0.05) ? PAPER : INK),
    ),
    coat: add(
      turned(22, [
        [
          [0, 0],
          [0.92, 0],
          [1, 0.05],
          [0.8, 0.4],
          [0.5, 0.85],
          [0.3, 1],
          [0, 1.03],
        ],
      ]),
    ),
    hat: add(
      turned(22, [
        [
          [0, 0.1],
          [1, -0.05],
          [1.02, 0.02],
          [0.62, 0.28],
          [0.5, 0.62],
          [0.22, 0.82],
          [0, 0.85],
        ],
      ]),
    ),
    block: add(block()),
    gable: add(gable),
    boot: add(
      body(16, 12, (t) => ({
        y: 0.42 - 0.12 * smooth(0.3, 1, t),
        z: mix(-0.75, 1.15, t),
        w: 0.62 * Math.sqrt(Math.max(1 - (2 * t - 1) ** 4, 0)),
        h: mix(0.44, 0.3, t) * Math.sqrt(Math.max(1 - (2 * t - 1) ** 4, 0)),
      })),
    ),
    dome: add(
      turned(20, [arc(8, [0, 0], 1, 0, Math.PI / 2).map(([r, y]) => [Math.max(r, 0), y] as const)]),
    ),
    // Upright, so the dots run round it
    whale: add(
      bent(body(40, 64, whaleAt), ([x, y, z]) => [x, z, -y]),
      ([x, y, z]) => whalePaint([x, -z, y]),
    ),
    leaf: add(leaf(0.36, 0.09)),
    drop: add(
      turned(10, [
        [
          [0, 0],
          [0.7, 0.12],
          [1, 0.3],
          [0.6, 0.62],
          [0, 1],
        ],
      ]),
    ),
  };
}
export type Shapes = ReturnType<typeof createShapes>;
