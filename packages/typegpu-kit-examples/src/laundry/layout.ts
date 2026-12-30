// Where the lines run and what hangs on them, for a wide picture and for a phone held upright

import type { Rope } from './ropes.ts';

export interface Shot {
  readonly target: readonly [number, number, number];
  readonly distance: number;
  readonly yaw: number;
  readonly pitch: number;
}

export interface Layout {
  /** Metres from the middle of the street to each house. */
  readonly walls: number;
  readonly ropes: readonly Rope[];
  /** The line each piece hangs on, and where along it. */
  readonly places: readonly (readonly [rope: number, x: number])[];
  readonly shots: { readonly open: Shot; readonly wide: Shot; readonly sock: Shot };
}

const WIDE: Layout = {
  walls: 3.15,
  ropes: [
    { y: 1.02, z: 0, half: 4.6 },
    { y: 2.2, z: -1.7, half: 4.6 },
  ],
  places: [
    [0, -1.98],
    [0, -1.98],
    [0, -0.2],
    [0, 1.3],
    [0, 2.12],
    [1, 0.1],
    [1, -1.95],
    [1, 2.15],
  ],
  shots: {
    open: { target: [-1.35, 0.5, 0], distance: 3.4, yaw: 0.2, pitch: -0.1 },
    wide: { target: [0.05, 0.72, 0], distance: 5.1, yaw: 0.03, pitch: -0.1 },
    sock: { target: [1.72, 0.55, 0], distance: 3.1, yaw: -0.2, pitch: -0.1 },
  },
};

const TALL: Layout = {
  walls: 1.55,
  ropes: [
    { y: 0.62, z: 0, half: 3 },
    { y: 1.95, z: -0.9, half: 3 },
    { y: 2.75, z: -1.9, half: 3 },
  ],
  places: [
    [0, -0.42],
    [0, -0.42],
    [1, 0.05],
    [2, 0.75],
    [0, 0.68],
    [1, 6],
    [2, -0.6],
    [1, 6],
  ],
  shots: {
    open: { target: [-0.3, 0.3, 0], distance: 4.1, yaw: 0.14, pitch: -0.1 },
    wide: { target: [0, 0.75, 0], distance: 5.6, yaw: 0.02, pitch: -0.1 },
    sock: { target: [0.55, 0.2, 0], distance: 3.6, yaw: -0.14, pitch: -0.1 },
  },
};

export function layoutFor(aspect: number): Layout {
  return aspect < 0.95 ? TALL : WIDE;
}
