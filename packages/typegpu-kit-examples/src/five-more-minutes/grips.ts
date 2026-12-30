import type { Vec3 } from 'wgpu-matrix';
import { LENGTH, PATCHES, SPACING, WIDTH } from './layout.ts';
import { particleAt, vertexAt } from './quilt.ts';
import type { Story } from './story.ts';

type Triple = [number, number, number];
type Now = Story['now'];

/** The hem's middle of each hand, in metres on the fabric. */
const GRASPS = [WIDTH / 2 - 0.3, WIDTH / 2 + 0.3].map((x) => ({
  particle: particleAt(x, SPACING * 2),
  vertex: vertexAt(x, SPACING * 0.5),
}));
/** Where the sleeper's feet spread the duvet to: points on the fabric, and in the world. */
const SPREADS = [-1, 1].flatMap((side) => [
  { particle: particleAt(side < 0 ? 0 : WIDTH, LENGTH), goal: [side * 1.2, 0.05, 1.5] as const },
  {
    particle: particleAt(side < 0 ? 0 : WIDTH, LENGTH * 0.42),
    goal: [side * 1.2, 0.05, 0.25] as const,
  },
]);
/** The hem's corners, and where across the bed they are taken. */
const CORNERS = [-1, 1].map((side) => ({
  particle: particleAt(side < 0 ? 0.1 : WIDTH - 0.1, 0),
  x: side * 1.05,
}));
const BUTTON = vertexAt(PATCHES.snooze.x, PATCHES.snooze.y);

/** Who holds the duvet, for its solver: the pointer by `grip`, the sleeper's hands and its feet. */
export const gripsOf = (now: Now, grip: number) => [
  { goal: [0, 0, 0] as Triple, grip, particle: 0, pull: 3.4, fist: 0.22 },
  ...now.hands.map((hand, k) => ({
    goal: hand.target,
    grip: hand.on === 'hem' ? hand.grip : 0,
    particle: GRASPS[k].particle,
    pull: 6,
    fist: 0.13,
  })),
  ...SPREADS.map(({ particle, goal }) => ({
    goal,
    grip: now.spread * 0.7,
    particle,
    pull: 4.5,
    fist: 0.3,
  })),
  ...CORNERS.map(({ particle, x }) => ({
    goal: [x, now.hem.y, now.hem.z] as Triple,
    grip: now.hem.grip,
    particle,
    pull: 5,
    fist: 0.2,
  })),
];

/** Where the sleeper's gloves are drawn: on the duvet, or raised beside its `shoulders`. */
export const graspsOf = (now: Now, shoulders: readonly Vec3[]) =>
  now.hands.map((hand, k) => ({
    free: [shoulders[k][0] * 1.25, shoulders[k][1] + 0.14, shoulders[k][2] + 0.24] as Triple,
    held: hand.held,
    along: [k === 0 ? 0.35 : -0.35, 0.8, 0.4] as Triple,
    vertex: hand.on === 'hem' ? GRASPS[k].vertex : BUTTON,
    back: [0, 0.4, -0.9] as Triple,
    curl: hand.curl,
  }));
