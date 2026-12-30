import type { Vec3 } from 'wgpu-matrix';
import { LENGTH, PATCHES, SPACING, WIDTH } from './layout.ts';
import { particleAt, vertexAt } from './quilt.ts';
import { GRASP, RAISED, type Story } from './story.ts';

type Triple = [number, number, number];
type Now = Story['now'];
type Joints = { readonly shoulders: readonly Vec3[]; readonly right: Vec3 };

/** The hem's middle of each hand, in metres on the fabric. */
const GRASPS = [WIDTH / 2 - GRASP, WIDTH / 2 + GRASP].map((x) => ({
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
/** Where else the hem is taken, across the bed in metres: between the hands and out to its corners. */
const HEMS = [-1.24, -0.78, -0.13, 0.13, 0.78, 1.24].map((x) => ({
  particle: particleAt(WIDTH / 2 + x, 0),
  x,
  /** The corners trail the hands. */
  low: Math.max(0, Math.abs(x) - 0.7),
  middle: Math.abs(x) < GRASP,
}));
const BUTTON = {
  vertex: vertexAt(PATCHES.snooze.x, PATCHES.snooze.y),
  particle: particleAt(PATCHES.snooze.x, PATCHES.snooze.y),
};

/** Where the sleeper holds Snooze up to be read, and where its slap presses it to, in the world. */
const SHOWN: Triple = [-0.47, 0.36, 0.86];
/** The sides of both buttons, on the fabric and where they are held up to be read. */
const SIDES = (['snooze', 'stop'] as const).flatMap((name, button) =>
  [-1, 1].map((side) => {
    const { x, y, halfX } = PATCHES[name];
    const off = side * halfX * 0.85;
    return {
      button,
      particle: particleAt(x + off, y),
      goal: [
        (button === 0 ? SHOWN[0] : -SHOWN[0]) + off * 0.92,
        // Its outer end hangs lower, as the duvet does
        SHOWN[1] - (side === (button === 0 ? -1 : 1) ? 0.1 : 0),
        SHOWN[2],
      ] as Triple,
    };
  }),
);
const DENT: Triple = [-0.45, 0.12, 0.84];

/** Who holds the duvet, for its solver: the pointer by `grip`, the sleeper's hands and its feet. */
export const gripsOf = (now: Now, grip: number) => [
  { goal: [0, 0, 0] as Triple, grip, particle: 0, pull: 3.6, fist: 0.32 },
  ...now.hands.map((hand, k) => ({
    ...(hand.on === 'hem'
      ? { goal: hand.target, particle: GRASPS[k].particle, pull: 9, fist: 0.13 }
      : {
          goal: hand.held > 0 ? DENT : SHOWN,
          particle: BUTTON.particle,
          pull: 1.3,
          fist: hand.held > 0 ? 0.4 : 0.55,
        }),
    grip: hand.grip,
  })),
  ...SPREADS.map(({ particle, goal }) => ({
    goal,
    grip: now.spread * 0.7,
    particle,
    pull: 4.5,
    fist: 0.3,
  })),
  ...HEMS.map(({ particle, x, low, middle }) => ({
    goal: [x, now.hem.y - low * now.hem.drape, now.hem.z] as Triple,
    grip: middle ? Math.max(now.hem.grip, now.hem.tug) : now.hem.grip,
    particle,
    pull: 9,
    fist: 0.2,
  })),
  ...SIDES.map(({ button, particle, goal }) => ({
    goal,
    grip: now.shown[button],
    particle,
    pull: 3,
    fist: 0.24,
  })),
];

/** Where the sleeper's gloves are drawn: on the duvet, or raised beside its shoulders as it turns. */
export const graspsOf = (now: Now, { shoulders, right }: Joints) => {
  /** A direction in the sleeper's frame: across it, up, and the way it faces. */
  const turned = (across: number, up: number, ahead: number): Triple => [
    right[0] * across - right[2] * ahead,
    up,
    right[2] * across + right[0] * ahead,
  ];
  return now.hands.map((hand, k) => {
    const side = k === 0 ? -1 : 1;
    const slaps = hand.on === 'snooze';
    const beside = turned(side * 0.17, 0.1, 0.14);
    return {
      free: beside.map(
        (off, axis) => (shoulders[k][axis] + off) * (1 - hand.raised) + RAISED[axis] * hand.raised,
      ) as Triple,
      held: hand.held,
      // Raised it shows its palm, and comes down flat
      along: slaps
        ? ([0.12, 0.8 - hand.held * 0.95, 0.4 + hand.held * 0.6] as Triple)
        : turned(side * -0.35, 0.8, 0.4),
      vertex: hand.on === 'hem' ? GRASPS[k].vertex : BUTTON.vertex,
      back: slaps ? ([0, 0.4 + hand.held * 0.6, -0.9 + hand.held] as Triple) : turned(0, 0.4, -0.9),
      size: hand.size,
      slaps: slaps ? 1 : 0,
    };
  });
};
