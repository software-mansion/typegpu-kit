// The pointer's stroke over the glass, and how fast it goes

import type { V3 } from './stage.ts';

/** Seconds over which its speed is measured, as its events come unevenly. */
const WINDOW = 0.05;
/** The least it is measured over, as one frame may hold the events of two. */
const LEAST = 0.025;

export function createStroke() {
  /** The frames it came through: seconds, x and z. */
  const trail: V3[] = [];
  const at: V3 = [0, 0, 0];
  const heading: V3 = [0, 0, 0];

  return {
    /** Where the pointer is on the glass. */
    at,
    /** Its velocity when its speed was last measured, in metres per second. */
    heading,
    move(to: V3) {
      for (let i = 0; i < 3; i++) at[i] = to[i]!;
    },
    /** Starts from where it is, which counts, as the next frame may be the last it lasts. */
    start() {
      trail.length = 0;
      trail.push([0, at[0], at[2]]);
    },
    /** Measures its speed over the last frames, the latest `dt` seconds long. */
    clock(dt: number) {
      trail.push([dt, at[0], at[2]]);
      let took = 0;
      let k = trail.length - 1;
      while (k > 0 && took < WINDOW) took += trail[k--]![0];
      const [, x, z] = trail[k]!;
      took = Math.max(took, LEAST);
      trail.splice(0, k);
      heading[0] = (at[0] - x) / took;
      heading[2] = (at[2] - z) / took;
      return Math.hypot(heading[0], heading[2]);
    },
  };
}
