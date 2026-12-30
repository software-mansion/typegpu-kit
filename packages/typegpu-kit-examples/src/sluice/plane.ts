// The silly thing airplane mode lifts: a frog in a toy plane. It waits by its row, takes off when
// the water comes, circles over the page and lands when the water leaves

import { clock, type instances } from '@typegpu/kit';
import { createFigure, type Part, type Shapes, type Triple } from './figure.ts';
import { AIRPLANE, terraceOf, type Plan } from './layout.ts';

const RED: Triple = [0.72, 0.045, 0.03];
const CREAM: Triple = [0.9, 0.8, 0.62];
export const FROG: Triple = [0.2, 0.52, 0.07];
export const BELLY: Triple = [0.62, 0.75, 0.25];
export const INK: Triple = [0.015, 0.015, 0.02];
export const WHITE: Triple = [0.9, 0.9, 0.86];
const GOLD: Triple = [0.9, 0.5, 0.06];

/** The plane, nose along -z, with its frog, in units of its length. */
const PARTS: readonly Part[] = [
  { shape: 'pill', at: [0, 0, 0], scale: [0.3, 1, 0.28], lean: Math.PI / 2, color: RED },
  { shape: 'ball', at: [0, 0, -0.46], scale: [0.27, 0.26, 0.2], color: CREAM },
  { shape: 'slab', at: [0, 0.03, -0.12], scale: [1.35, 0.055, 0.32], color: CREAM },
  { shape: 'slab', at: [-0.52, 0.035, -0.12], scale: [0.16, 0.057, 0.325], color: RED },
  { shape: 'slab', at: [0.52, 0.035, -0.12], scale: [0.16, 0.057, 0.325], color: RED },
  { shape: 'slab', at: [0, 0.03, 0.47], scale: [0.5, 0.045, 0.18], color: CREAM },
  { shape: 'slab', at: [0, 0.15, 0.49], scale: [0.045, 0.26, 0.17], color: RED },
  { shape: 'slab', at: [0, 0, -0.585], scale: [0.62, 0.06, 0.02], color: INK, spins: true },
  { shape: 'ball', at: [0, 0, -0.59], scale: [0.09, 0.09, 0.1], color: GOLD },
  { shape: 'ball', at: [-0.2, -0.17, -0.18], scale: [0.07, 0.14, 0.14], color: INK },
  { shape: 'ball', at: [0.2, -0.17, -0.18], scale: [0.07, 0.14, 0.14], color: INK },
  // The pilot
  { shape: 'ball', at: [0, 0.17, 0.1], scale: [0.26, 0.24, 0.24], color: FROG },
  { shape: 'ball', at: [0, 0.32, 0.05], scale: [0.36, 0.25, 0.3], color: FROG },
  { shape: 'ball', at: [0, 0.285, 0.0], scale: [0.3, 0.16, 0.25], color: BELLY },
  { shape: 'ball', at: [-0.12, 0.43, 0.03], scale: [0.145, 0.145, 0.145], color: FROG },
  { shape: 'ball', at: [0.12, 0.43, 0.03], scale: [0.145, 0.145, 0.145], color: FROG },
  { shape: 'ball', at: [-0.125, 0.46, -0.005], scale: [0.115, 0.11, 0.115], color: WHITE, roughness: 0.1 },
  { shape: 'ball', at: [0.125, 0.46, -0.005], scale: [0.115, 0.11, 0.115], color: WHITE, roughness: 0.1 },
  { shape: 'ball', at: [-0.125, 0.485, -0.045], scale: [0.06, 0.06, 0.05], color: INK, roughness: 0.1 },
  { shape: 'ball', at: [0.125, 0.485, -0.045], scale: [0.06, 0.06, 0.05], color: INK, roughness: 0.1 },
  { shape: 'slab', at: [0, 0.2, 0.08], scale: [0.29, 0.07, 0.27], color: GOLD },
  { shape: 'slab', at: [0.06, 0.2, 0.32], scale: [0.09, 0.03, 0.3], color: GOLD },
];
export const PLANE_PARTS = PARTS.length;

/** Depth over the lip that starts the engine. */
const FLOWS = 0.03;
/** Seconds of water before take-off. */
const WARMING = 0.9;
/** Seconds of a round over the page. */
const ROUND = 7.5;
const HEIGHT = 1.35;
/** Heading on its stand. */
const PARKED = -2;

export function createPlane(things: instances.Instances, shapes: Shapes) {
  const figure = createFigure(things, shapes, PARTS);
  let warm = 0;
  let aloft = 0;
  let round = 0;
  let spin = 0;

  return {
    /** Follows the depth of water over its row's lip. */
    update(dt: number, plan: Plan, depth: number, seconds: number) {
      const flows = depth > FLOWS;
      warm = Math.min(WARMING, Math.max(0, warm + (flows ? dt : -dt * 2)));
      const flying = warm >= WARMING;
      aloft += ((flying ? 1 : 0) - aloft) * clock.ease(dt, flying ? 0.9 : 1.6);
      if (aloft < 0.004 && !flying) round = 0;
      else round += (dt / ROUND) * Math.min(1, aloft * 2.5);
      if (warm > 0 || aloft > 0.01) spin += dt * (5 + 45 * Math.max(aloft, warm / WARMING));

      // From its stand onto a round over the page
      const size = 0.98 * Math.max(0.72, plan.unit);
      const lift = aloft * aloft * (3 - 2 * aloft);
      const angle = round * Math.PI * 2 + 0.5;
      const [wide, deep] = [plan.width * 0.36, plan.height * 0.3];
      const stand = [plan.stand[0] - plan.width / 2, plan.stand[1] - plan.height / 2] as const;
      const x = stand[0] + (Math.cos(angle) * wide - stand[0]) * lift;
      const z = stand[1] + (Math.sin(angle) * deep - stand[1]) * lift;
      const bob = Math.sin(seconds * 2.3) * 0.05 * lift;
      const y = terraceOf(AIRPLANE) + 0.26 * size + lift * HEIGHT + bob;

      const ahead = Math.atan2(-Math.sin(angle) * wide, Math.cos(angle) * deep) + Math.PI;
      const turn = Math.atan2(Math.sin(ahead - PARKED), Math.cos(ahead - PARKED));
      figure.pose({
        at: [x, y, z],
        size,
        pitch: 0.1 * lift,
        heading: PARKED + turn * Math.min(1, aloft * 1.6),
        roll: 0.3 * lift + Math.sin(seconds * 1.9) * 0.05 * lift,
        spin,
      });
    },
  };
}
