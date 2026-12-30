// A frog that waits on the dry lip and hops onto its lily pad once the pond is deep enough

import type { instances } from '@typegpu/kit';
import { createFigure, type Part, type Shapes, type Triple } from './figure.ts';
import { AIRPLANE, terraceOf, type Plan } from './layout.ts';
import { BELLY, FROG, INK, WHITE } from './plane.ts';

const PAD: Triple = [0.1, 0.36, 0.09];
const LOTUS: Triple = [0.95, 0.42, 0.58];

const FROG_BODY: readonly Part[] = [
  { shape: 'ball', at: [0, 0.27, 0.06], scale: [0.78, 0.56, 0.76], color: FROG },
  { shape: 'ball', at: [0, 0.24, -0.08], scale: [0.62, 0.44, 0.6], color: BELLY },
  { shape: 'ball', at: [0, 0.5, -0.14], scale: [0.72, 0.42, 0.52], color: FROG },
  { shape: 'ball', at: [0, 0.44, -0.2], scale: [0.6, 0.26, 0.46], color: BELLY },
  { shape: 'ball', at: [-0.36, 0.14, 0.14], scale: [0.3, 0.3, 0.52], color: FROG },
  { shape: 'ball', at: [0.36, 0.14, 0.14], scale: [0.3, 0.3, 0.52], color: FROG },
  { shape: 'ball', at: [-0.27, 0.05, -0.32], scale: [0.26, 0.1, 0.26], color: FROG },
  { shape: 'ball', at: [0.27, 0.05, -0.32], scale: [0.26, 0.1, 0.26], color: FROG },
];
const FROG_EYES: readonly Part[] = [-1, 1].flatMap((side): Part[] => [
  { shape: 'ball', at: [side * 0.21, 0.72, -0.14], scale: [0.29, 0.29, 0.29], color: FROG },
  {
    shape: 'ball',
    at: [side * 0.22, 0.75, -0.2],
    scale: [0.23, 0.22, 0.2],
    color: WHITE,
    roughness: 0.1,
  },
  {
    shape: 'ball',
    at: [side * 0.215, 0.765, -0.28],
    scale: [0.12, 0.13, 0.07],
    color: INK,
    roughness: 0.1,
  },
]);
const SEAT: readonly Part[] = [
  { shape: 'ball', at: [0, 0, 0], scale: [1.5, 0.08, 1.35], color: PAD },
  { shape: 'ball', at: [0.62, 0.12, 0.34], scale: [0.3, 0.26, 0.3], color: LOTUS },
  { shape: 'ball', at: [0.62, 0.2, 0.34], scale: [0.14, 0.18, 0.14], color: [0.95, 0.62, 0.1] },
];
export const FROG_PARTS = FROG_BODY.length + FROG_EYES.length + SEAT.length;

/** Depth of the pond that carries the pad and the frog. */
const FLOATS = 0.1;
/** Seconds of a hop. */
const HOP = 0.6;
const POND_BED = 0.24;

export function createFrog(things: instances.Instances, shapes: Shapes) {
  const seat = createFigure(things, shapes, SEAT);
  const frog = createFigure(things, shapes, [...FROG_BODY, ...FROG_EYES]);
  /** From its waiting place, 0, to the pad, 1. */
  let over = 0;

  return {
    /** Follows the depth of the pond. */
    update(dt: number, plan: Plan, depth: number, seconds: number) {
      const goal = depth > (over > 0.5 ? FLOATS * 0.6 : FLOATS) ? 1 : 0;
      over = goal > over ? Math.min(1, over + dt / HOP) : Math.max(0, over - dt / HOP);

      const size = 0.54 * Math.max(0.8, plan.unit);
      const top = terraceOf(AIRPLANE) - 0.02;
      const [padX, padY] = [plan.pad[0] - plan.width / 2, plan.pad[1] - plan.height / 2];
      const [waitX, waitY] = [plan.wait[0] - plan.width / 2, plan.wait[1] - plan.height / 2];
      const water = top - POND_BED + Math.max(0.02, depth);
      const bob = Math.sin(seconds * 1.3) * 0.012;
      seat.pose({
        at: [padX, water + bob, padY],
        size,
        pitch: Math.sin(seconds * 1.1) * 0.03,
        heading: 0.4 + Math.sin(seconds * 0.4) * 0.12,
        roll: Math.sin(seconds * 0.9) * 0.03,
      });

      const arc = Math.sin(over * Math.PI);
      const rest = top + (water + bob + 0.03 - top) * over;
      const landing = Math.max(0, 1 - Math.abs(over - 0.94) * 12) * (over < 1 ? 1 : 0);
      frog.pose({
        at: [waitX + (padX - waitX) * over, rest + arc * 0.75, waitY + (padY - waitY) * over],
        size,
        pitch: arc * 0.35,
        heading: Math.PI + 0.35 - over * 0.6,
        roll: 0,
        squash: 0.22 * landing - 0.16 * arc + 0.03 * Math.sin(seconds * 2.6),
      });
    },
  };
}
