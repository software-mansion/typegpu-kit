// What the tiles say about the roads on them: which sides they cross, and how high they run

import { d, type TgpuRoot } from 'typegpu';
import type { Model } from '../models.ts';
import { riversOf, roadsOf } from './collapse.ts';
import { MAX_VARIANTS } from './options.ts';
import { GROUND, SIDES, type Rules } from './rules.ts';
import type { TileName } from './tiles.ts';

/** Heights along a road, from one side of its cell to the other. */
export const SAMPLES = 9;

const Road = d.struct({
  /** The sides the road crosses, a bit each. */
  sides: d.u32,
  /** The sides a river crosses. */
  rivers: d.u32,
  /** Its height over the ground, from the first side it crosses to the opposite one. */
  heights: d.arrayOf(d.f32, SAMPLES),
});

type Mesh = Pick<Model['meshes'][number], 'positions' | 'indices'>;

/** The height of the highest surface of `mesh` over a point. */
function topAt({ positions, indices }: Mesh, x: number, z: number) {
  let top = 0;
  for (let t = 0; t < indices.length; t += 3) {
    const [a, b, c] = [0, 1, 2].map((k) => {
      const i = indices[t + k] * 3;
      return { x: positions[i] - x, y: positions[i + 1], z: positions[i + 2] - z };
    });
    const weights = [b.x * c.z - c.x * b.z, c.x * a.z - a.x * c.z, a.x * b.z - b.x * a.z];
    const area = weights[0] + weights[1] + weights[2];
    if (Math.abs(area) < 1e-9 || weights.some((weight) => weight / area < -1e-6)) continue;
    top = Math.max(top, (a.y * weights[0] + b.y * weights[1] + c.y * weights[2]) / area);
  }
  return top;
}

/** From the middle of a side towards the middle of the tile, for each side of a tile unturned. */
const MIDDLES = [
  [0, -0.5],
  [0.5, 0],
  [0, 0.5],
  [-0.5, 0],
] as const;
/** Keeps the ends off the seam between two tiles. */
const INSET = 0.98;

/** A row per variant of `rules`, for the stages that build beside the roads and drive on them. */
export function createRoads(root: TgpuRoot, rules: Rules, meshOf: (tile: TileName) => Mesh) {
  const masks = roadsOf(rules);
  const waters = riversOf(rules);
  return root.createReadonly(
    d.arrayOf(Road, MAX_VARIANTS),
    Array.from({ length: MAX_VARIANTS }, (_, i) => {
      const variant = rules.variants[i];
      const sides = masks[i] ?? 0;
      const crossed = waters[i] ?? 0;
      if (!variant || sides === 0) {
        return { sides: 0, rivers: crossed, heights: Array<number>(SAMPLES).fill(0) };
      }
      // Only a straight road goes over a bridge, so the height of any other is that of its middle
      const straight = sides === 0b0101 || sides === 0b1010;
      const side = (Math.log2(sides & -sides) - variant.turn + SIDES) % SIDES;
      const [x, z] = straight ? MIDDLES[side] : [0, 0];
      const mesh = meshOf(variant.tile);
      const heights = Array.from({ length: SAMPLES }, (_unused, s) => {
        const along = (1 - (2 * s) / (SAMPLES - 1)) * INSET;
        return topAt(mesh, x * along, z * along) - GROUND;
      });
      return { sides, rivers: crossed, heights };
    }),
  );
}
export type Roads = ReturnType<typeof createRoads>;
