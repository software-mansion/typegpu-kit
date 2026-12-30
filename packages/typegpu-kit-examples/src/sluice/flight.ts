// The silly thing airplane mode lifts: a frog waits on the dry lip, hops into its toy plane when the
// water comes, circles over the page, and lands and hops out again when the water leaves

import { clock, type instances } from '@typegpu/kit';
import { createFigure, type Part, type Shapes, type Triple } from './figure.ts';
import { AIRPLANE, terraceOf, type Plan } from './layout.ts';

const RED: Triple = [0.72, 0.045, 0.03];
const CREAM: Triple = [0.9, 0.8, 0.62];
const GREEN: Triple = [0.2, 0.52, 0.07];
const BELLY: Triple = [0.62, 0.75, 0.25];
const INK: Triple = [0.015, 0.015, 0.02];
const WHITE: Triple = [0.9, 0.9, 0.86];
const GOLD: Triple = [0.9, 0.5, 0.06];

/** The plane in units of its length. */
const PLANE: readonly Part[] = [
  { shape: 'pill', at: [0, 0, 0], scale: [0.36, 1, 0.3], lean: Math.PI / 2, color: RED },
  { shape: 'ball', at: [0, 0, -0.46], scale: [0.3, 0.28, 0.2], color: CREAM },
  { shape: 'ball', at: [0, 0.11, 0.1], scale: [0.34, 0.14, 0.36], color: INK },
  { shape: 'slab', at: [0, 0.03, -0.12], scale: [1.35, 0.055, 0.32], color: CREAM },
  { shape: 'slab', at: [-0.52, 0.035, -0.12], scale: [0.16, 0.057, 0.325], color: RED },
  { shape: 'slab', at: [0.52, 0.035, -0.12], scale: [0.16, 0.057, 0.325], color: RED },
  { shape: 'slab', at: [0, 0.03, 0.47], scale: [0.5, 0.045, 0.18], color: CREAM },
  { shape: 'slab', at: [0, 0.15, 0.49], scale: [0.045, 0.26, 0.17], color: RED },
  { shape: 'slab', at: [0, 0, -0.585], scale: [0.62, 0.06, 0.02], color: INK, spins: true },
  { shape: 'ball', at: [0, 0, -0.59], scale: [0.09, 0.09, 0.1], color: GOLD },
  { shape: 'ball', at: [-0.2, -0.17, -0.18], scale: [0.07, 0.14, 0.14], color: INK },
  { shape: 'ball', at: [0.2, -0.17, -0.18], scale: [0.07, 0.14, 0.14], color: INK },
];

const eye = (side: number): readonly Part[] => [
  { shape: 'ball', at: [side * 0.21, 0.72, -0.14], scale: [0.29, 0.29, 0.29], color: GREEN },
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
];

/** The frog in units of its width, on its feet. */
const FROG: readonly Part[] = [
  { shape: 'ball', at: [0, 0.27, 0.06], scale: [0.78, 0.56, 0.76], color: GREEN },
  { shape: 'ball', at: [0, 0.24, -0.08], scale: [0.62, 0.44, 0.6], color: BELLY },
  { shape: 'ball', at: [0, 0.5, -0.14], scale: [0.72, 0.42, 0.52], color: GREEN },
  { shape: 'ball', at: [0, 0.44, -0.2], scale: [0.6, 0.26, 0.46], color: BELLY },
  { shape: 'ball', at: [-0.36, 0.14, 0.14], scale: [0.3, 0.3, 0.52], color: GREEN },
  { shape: 'ball', at: [0.36, 0.14, 0.14], scale: [0.3, 0.3, 0.52], color: GREEN },
  { shape: 'ball', at: [-0.27, 0.05, -0.32], scale: [0.26, 0.1, 0.26], color: GREEN },
  { shape: 'ball', at: [0.27, 0.05, -0.32], scale: [0.26, 0.1, 0.26], color: GREEN },
  ...eye(-1),
  ...eye(1),
];
export const FLIGHT_PARTS = PLANE.length + FROG.length;

/** Depth over the lip that calls the frog. */
const FLOWS = 0.03;
/** Seconds of its hop, and of the engine warming up. */
const HOP = 0.65;
const WARMING = 0.5;
/** Seconds of a round over the page, and how high it goes. */
const ROUND = 7.5;
const HEIGHT = 1.35;
/** The plane's heading on its stand, and the frog's while it waits, looking at us. */
const PARKED = -2;
const WAITING = Math.PI + 0.35;

const towards = (from: number, to: number, share: number) =>
  from + Math.atan2(Math.sin(to - from), Math.cos(to - from)) * share;

export function createFlight(things: instances.Instances, shapes: Shapes) {
  const plane = createFigure(things, shapes, PLANE);
  const frog = createFigure(things, shapes, FROG);
  /** From the lip, 0, to its seat, 1. */
  let seated = 0;
  let warm = 0;
  let aloft = 0;
  let round = 0;
  let spin = 0;

  return {
    /** Follows the depth of water over the last row's lip. */
    update(dt: number, plan: Plan, depth: number, seconds: number) {
      const called = depth > FLOWS;
      const landed = aloft < 0.01;
      if (called) seated = Math.min(1, seated + dt / HOP);
      else if (landed) seated = Math.max(0, seated - dt / HOP);
      warm = called && seated === 1 ? Math.min(WARMING, warm + dt) : Math.max(0, warm - dt * 2);
      const flying = warm === WARMING;
      aloft += ((flying ? 1 : 0) - aloft) * clock.ease(dt, flying ? 0.9 : 1.6);
      if (landed && !flying) round = 0;
      else round += (dt / ROUND) * Math.min(1, aloft * 2.5);
      if (warm > 0 || !landed) spin += dt * (5 + 45 * Math.max(aloft, warm / WARMING));

      // From its stand onto a round over the right of the page, clear of the words
      const size = 1.02 * Math.max(0.72, plan.unit);
      const lift = aloft * aloft * (3 - 2 * aloft);
      const angle = round * Math.PI * 2 + 0.9;
      const [wide, deep] = [plan.width * 0.3, plan.height * 0.34];
      const stand = [plan.stand[0] - plan.width / 2, plan.stand[1] - plan.height / 2] as const;
      const x = stand[0] + (Math.cos(angle) * wide + plan.width * 0.14 - stand[0]) * lift;
      const z = stand[1] + (Math.sin(angle) * deep - stand[1]) * lift;
      const ground = terraceOf(AIRPLANE);
      const y = ground + 0.26 * size + lift * HEIGHT + Math.sin(seconds * 2.3) * 0.05 * lift;
      const ahead = Math.atan2(-Math.sin(angle) * wide, Math.cos(angle) * deep) + Math.PI;
      const heading = towards(PARKED, ahead, Math.min(1, aloft * 1.6));
      const pitch = 0.1 * lift;
      const roll = 0.3 * lift + Math.sin(seconds * 1.9) * 0.05 * lift;
      plane.pose({ at: [x, y, z], size, pitch, heading, roll, spin });

      const arc = Math.sin(seated * Math.PI);
      const wait = [plan.wait[0] - plan.width / 2, plan.wait[1] - plan.height / 2] as const;
      const seat = [x - Math.sin(-heading) * 0.1 * size, z + Math.cos(heading) * 0.1 * size];
      const sits = y - 0.06 * size;
      const lands = Math.max(0, 1 - Math.abs(seated - 0.94) * 12) * (seated < 1 ? 1 : 0);
      frog.pose({
        at: [
          wait[0] + (seat[0]! - wait[0]) * seated,
          ground - 0.03 + (sits - ground + 0.03) * seated + arc * 0.8,
          wait[1] + (seat[1]! - wait[1]) * seated,
        ],
        size: (0.58 - 0.08 * seated) * Math.max(0.8, plan.unit),
        pitch: pitch * seated + arc * 0.3,
        heading: towards(WAITING, heading, seated),
        roll: roll * seated,
        squash: 0.22 * lands - 0.16 * arc + 0.03 * Math.sin(seconds * 2.6),
      });
    },
  };
}
