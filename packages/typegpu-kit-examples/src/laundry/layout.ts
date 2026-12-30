// Where the lines run and what hangs on them, for a wide picture and for a phone held upright

import { PIECE } from './pieces.ts';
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
  /** The pieces that stay in the basket. */
  readonly idle: readonly number[];
  /** Where the cat sleeps, and where along the front line the pigeon sits. */
  readonly cat: { readonly rope: number; readonly x: number };
  readonly pigeon: number;
  /** The sign on the right; the one on the left mirrors it. */
  readonly signs: { readonly x: number; readonly y: number; readonly z: number };
  /** How the last piece of a gust passes the camera: metres to its left, and metres a second up. */
  readonly passing: { readonly left: number; readonly rise: number };
  readonly shots: { readonly open: Shot; readonly wide: Shot; readonly sock: Shot };
}

const WIDE: Layout = {
  walls: 3.15,
  idle: [],
  ropes: [
    { y: 1.02, z: 0, half: 4.6 },
    { y: 2.2, z: -1.7, half: 4.6 },
    { y: 3.42, z: -3.4, half: 4.6 },
    { y: 3.5, z: -6.8, half: 4.6 },
  ],
  cat: { rope: 1, x: 1.75 },
  pigeon: 0.42,
  passing: { left: 0.85, rise: 0.9 },
  signs: { x: 2.55, y: 2.62, z: -0.9 },
  places: [
    [0, -1.98],
    [0, -1.98],
    [0, -0.2],
    [0, 1.3],
    [0, 2.12],
    [1, -0.1],
    [1, -2.05],
    [2, 0.05],
    [2, -2.0],
    [2, 2.25],
    [3, -0.9],
    [3, 1.1],
  ],
  shots: {
    open: { target: [-0.95, 0.66, 0], distance: 4.4, yaw: 0.2, pitch: -0.1 },
    wide: { target: [0.05, 0.72, 0], distance: 5.1, yaw: 0.03, pitch: -0.1 },
    sock: { target: [1.9, 0.6, 0], distance: 2.9, yaw: 0.16, pitch: -0.24 },
  },
};

const TALL: Layout = {
  walls: 1.55,
  ropes: [
    { y: 0.62, z: 0, half: 3 },
    { y: 1.95, z: -0.9, half: 3 },
    { y: 2.52, z: -1.4, half: 3 },
    { y: 3.7, z: -3.6, half: 3 },
  ],
  // Too narrow for all of it
  idle: [PIECE.boxers, PIECE.scarf, PIECE.pillowcase, PIECE.curtain, PIECE.cloth, PIECE.dishcloth],
  cat: { rope: 2, x: 0.46 },
  pigeon: 1.02,
  passing: { left: 0.25, rise: -0.1 },
  signs: { x: 0.6, y: 3.02, z: -0.5 },
  places: [
    [0, -0.42],
    [0, -0.42],
    [1, 0.05],
    [2, 0.98],
    [0, 0.68],
    [3, 0.05],
    [2, -0.88],
    [1, 0],
    [3, 1.9],
    [3, 0],
    [3, 0],
    [3, 0],
  ],
  shots: {
    open: { target: [0.04, 0.78, 0], distance: 6.3, yaw: 0.14, pitch: -0.1 },
    wide: { target: [0, 0.92, 0], distance: 6.7, yaw: 0.02, pitch: -0.1 },
    sock: { target: [0.5, 0.78, 0], distance: 3.5, yaw: 0.06, pitch: -0.2 },
  },
};

export function layoutFor(aspect: number): Layout {
  return aspect < 0.95 ? TALL : WIDE;
}
