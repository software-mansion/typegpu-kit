// Where things stand on a wide screen and on a narrow one: the time, the sun's home, the stones
// between them and the camera

import { sizeOf, type Face } from './digits.ts';
import type { Vec3 } from './stones.ts';

export const FOV = 0.5;
export const PITCH = -0.06;

export interface Box {
  readonly left: number;
  readonly right: number;
  readonly low: number;
  readonly high: number;
}

export interface Layout {
  readonly face: Face;
  /** Where the sun hangs when the shadow tells the time. */
  readonly home: Vec3;
  /** The shares of the way from the sun to the wall the stones hang between. */
  readonly reach: readonly [near: number, far: number];
  /** The part of the wall the shadow map covers. */
  readonly wall: Box;
  /** How far the sun can be taken. */
  readonly limits: Box;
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
    wall: { left: -10, right: 10, low: -2.5, high: 10 },
    limits: { left: -4, right: 2.8, low: 0.6, high: 5.8 },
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
    wall: { left: -6.5, right: 6.5, low: -2.5, high: 14 },
    limits: { left: -2, right: 2, low: 1, high: 11 },
    target: [0, 5.9, 0],
    frame: [5.6, 13],
    yaw: 0.06,
    steal: [-0.45, 0.35],
    swing: 0.2,
  },
};

/** World units the stones keep above the time, as the camera sees them at rest. */
const GAP = 0.22;
/** How far a drifting stone goes along its ray, as a share of its distance from the sun. */
export const DRIFT = 0.1;

/**
 * Returns the shares of the way from the sun to a point of the wall that its stone may hang at
 * without standing before the time. For a whole piece, ask for its lowest point.
 */
export function reachOf({ home, face, target, frame, reach: [near, far] }: Layout) {
  const distance = frame[1] / 2 / Math.tan(FOV / 2);
  const eye = target[1] + Math.sin(PITCH) * distance;
  const top = face.center[1] + (sizeOf(face.stacked)[1] * face.scale) / 2 + GAP;
  return (y: number): readonly [near: number, far: number] => {
    /** Whether the eye sees the stone in front of the time, at the far end of its drift. */
    const covers = (hangs: number) => {
      const share = hangs * (1 + 1.6 * DRIFT);
      const closer = distance / (distance - home[2] * (1 - share));
      return eye + (home[1] + (y - home[1]) * share - eye) * closer < top;
    };
    let most = far;
    while (most > near + 0.05 && covers(most)) most -= 0.01;
    return [near, most];
  };
}
