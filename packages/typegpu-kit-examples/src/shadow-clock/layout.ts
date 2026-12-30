// Where things stand on a wide screen and on a narrow one: the time, the sun's home, the stones
// between them and the camera

import { sizeOf, type Face } from './digits.ts';
import type { Vec3 } from './stones.ts';

export const FOV = 0.5;
export const PITCH = -0.06;

export interface Layout {
  readonly face: Face;
  /** Where the sun hangs when the shadow tells the time. */
  readonly home: Vec3;
  /** The shares of the way from the sun to the wall the stones hang between. */
  readonly reach: readonly [near: number, far: number];
  readonly limits: { left: number; right: number; low: number; high: number };
  /** What the camera looks at, and the width and height of the wall it keeps in view. */
  readonly target: Vec3;
  readonly frame: readonly [width: number, height: number];
  readonly yaw: number;
  /** How far the idle round pulls a stone's shadow out of the time, in world units. */
  readonly steal: readonly [x: number, y: number];
  /** Radians the sun swings by itself. */
  readonly swing: number;
}

/** The time in one row, and for a narrow screen in two. */
export const LAYOUTS: { readonly wide: Layout; readonly tall: Layout } = {
  wide: {
    face: { center: [0.8, 1.78], scale: 1, stacked: false },
    home: [-2.5, 4.8, 5.8],
    reach: [0.24, 0.8],
    limits: { left: -4, right: 4, low: 0.6, high: 5.8 },
    target: [0.25, 3.35, 0],
    frame: [11.8, 7.8],
    yaw: 0.06,
    steal: [-1.3, 0.5],
    swing: 0.36,
  },
  tall: {
    face: { center: [0.1, 4.2], scale: 1.28, stacked: true },
    home: [-1.2, 10, 5.8],
    reach: [0.18, 0.75],
    limits: { left: -2, right: 2, low: 1, high: 11 },
    target: [0, 5.9, 0],
    frame: [5.6, 13],
    yaw: 0.06,
    steal: [-0.45, 0.35],
    swing: 0.2,
  },
};

/** World units the stones keep clear of the time, as the camera sees them at rest. */
const GAP = 0.22;

/** Farthest a drifting stone goes from the sun, against where it hangs. */
const DRIFTS = 1.12;

/**
 * Returns the shares of the way from the sun to a point of the wall that its stone may hang at
 * without standing before the time. For a whole piece, ask for its lower right corner.
 *
 * @param beside whether stones may also hang left of the time, which a turned camera would see
 *   before it
 */
export function reachOf(layout: Layout, beside: boolean) {
  const { home, face, target, frame } = layout;
  const [near, far] = layout.reach;
  const distance = frame[1] / 2 / Math.tan(FOV / 2);
  const eye = target[1] + Math.sin(PITCH) * distance;
  const [wide, high] = sizeOf(face.stacked);
  const top = face.center[1] + (high * face.scale) / 2 + GAP;
  const left = beside ? face.center[0] - (wide * face.scale) / 2 - GAP : -Infinity;
  return (x: number, y: number) => {
    const covers = (hangs: number) => {
      const share = hangs * DRIFTS;
      const closer = distance / (distance - home[2] * (1 - share));
      const up = eye + (home[1] + (y - home[1]) * share - eye) * closer;
      const across = target[0] + (home[0] + (x - home[0]) * share - target[0]) * closer;
      return up < top && across > left;
    };
    let most = far;
    while (most > near + 0.05 && covers(most)) most -= 0.01;
    return [near, most] as const;
  };
}
