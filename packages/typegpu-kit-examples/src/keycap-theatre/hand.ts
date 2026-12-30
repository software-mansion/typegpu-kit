import type { Bones, V3 } from './bones.ts';
import { Matter } from './palette.ts';

const SIZE = 1.18;
/** Knuckle, the finger's three lengths, its radius and the way it leans, thumb side first. */
const FINGERS = [
  { knuckle: [-5.4, -3.6], lengths: [6.4, 4.4, 3.3], radius: 1.9, lean: -0.1 },
  { knuckle: [-1.4, -2.7], lengths: [6.9, 4.8, 3.4], radius: 1.95, lean: 0.02 },
  { knuckle: [2.5, -3.5], lengths: [6.3, 4.4, 3.2], radius: 1.85, lean: 0.14 },
  { knuckle: [6, -5.3], lengths: [4.8, 3.3, 2.7], radius: 1.6, lean: 0.28 },
] as const;
const WRIST: V3 = [1.4, -19, 0];

/** How a hand is held: each finger's curl from 0 to 1, thumb first, and how far they spread. */
export interface Grip {
  readonly curl: readonly [number, number, number, number, number];
  readonly spread: number;
  /** How far the index finger bears down on the key under it, from 0 to 1. */
  readonly tap: number;
}

/**
 * Poses the back of a right hand that reaches up the board, `lift` keys out of it and moved `by`
 * across it. Returns where the tip of its index finger is, for which `only` adds no bones.
 */
export function poseHand(
  bones: Bones,
  grip: Grip,
  lift: number,
  time: number,
  by: readonly [number, number],
  only = false,
): readonly [number, number] {
  const at = (x: number, y: number, z: number): V3 => [
    x * SIZE + by[0],
    y * SIZE + by[1],
    z * SIZE + lift,
  ];
  const { skin, nail } = Matter;
  const add = (a: V3, r0: number, b: V3, r1: number, matter: number, melt: number) => {
    if (!only) bones.add(at(...a), r0 * SIZE, at(...b), r1 * SIZE, matter, melt * SIZE);
  };
  let index: V3 = [0, 0, 0];
  const sway = Math.sin(time * 1.7) * 0.3;

  add([WRIST[0], -78, -2], 6.4, WRIST, 4.3, skin, 2);
  FINGERS.forEach(({ knuckle, lengths, radius, lean }, i) => {
    const [x, y] = knuckle;
    const curl = Math.min(1, Math.max(0, grip.curl[i + 1]! + Math.sin(time * 2.1 + i) * 0.02));
    add([WRIST[0] + (i - 1.5) * 1.8, -16, 0], 3.3, [x, y, 0.8], radius * 1.32, skin, 1.6);
    const way = lean * (0.5 + grip.spread * 1.7);
    let from: V3 = [x, y, 0.9];
    let bend = -0.12;
    let thick = radius * 1.08;
    for (let joint = 0; joint < 3; joint++) {
      // Fingers curl under the palm, so they shorten and dive below the board
      bend +=
        curl * [1.25, 1.5, 1.1][joint]! + (i === 0 ? grip.tap * [0.02, 0.22, 0.3][joint]! : 0);
      const reach = lengths[joint]! * Math.cos(bend);
      const to: V3 = [
        from[0] + Math.sin(way) * reach + sway * 0.05 * grip.spread,
        from[1] + Math.cos(way) * reach,
        from[2] - Math.sin(bend) * lengths[joint]!,
      ];
      const next = thick * 0.9;
      add(from, thick, to, next, skin, 0.5);
      if (joint === 2 && curl < 0.5) {
        const shown = 1 - curl * 2;
        add(
          [to[0] - Math.sin(way) * 0.7, to[1] - Math.cos(way) * 0.7, to[2] + next * 0.55],
          next * 0.62 * shown,
          [to[0] + Math.sin(way) * 0.5, to[1] + Math.cos(way) * 0.5, to[2] + next * 0.5],
          next * 0.6 * shown,
          nail,
          0,
        );
      }
      from = to;
      thick = next;
    }
    if (i === 0) index = at(...from);
  });

  // The thumb opens away from the palm, or folds across it
  const out = 1 - grip.curl[0];
  const base: V3 = [-3.4, -14.2, 0.4];
  const middle: V3 = [-7.6 - out * 1.6, -10.4 + out * 0.6, 1];
  const joint: V3 = [middle[0] - out * 3.6 + (1 - out) * 1.6, middle[1] + 4.2 - out * 0.9, 1.4];
  const tip: V3 = [joint[0] - out * 2.2 + (1 - out) * 3, joint[1] + 3.4 - (1 - out) * 1.4, 1.2];
  add(base, 3.1, middle, 2.5, skin, 1.6);
  add(middle, 2.4, joint, 2, skin, 0.8);
  add(joint, 2, tip, 1.65, skin, 0.5);
  return [index[0], index[1]];
}
