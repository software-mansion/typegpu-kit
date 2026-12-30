// The dam round the last ring: how long the flood has leaned on it, and how it gives way

import { CORE, PERIOD } from './grid.ts';
import { clamp, smooth } from './flight.ts';
import { DAM } from './water.ts';

/**
 * The dam gives way once `depth` of water has leaned on it for `holds` seconds, or after `patience`
 * for a flood that found no way in. The breach opens to `width` in `opens` seconds, and the flood
 * runs at `slow` of its pace while the eye is on it.
 */
const BURST = { depth: 0.1, holds: 0.6, patience: 8.5, opens: 0.55, width: 0.42, slow: 0.55 };
/** Seconds the eye takes to come down to the dam, stays after the breach, and leaves. */
const WATCH = { comes: 0.9, stays: 1.35, leaves: 1.3 };

export type Dam = ReturnType<typeof createDam>;

export function createDam() {
  let strain = 0;
  const [x, z] = [Math.cos(DAM.angle) * PERIOD, Math.sin(DAM.angle) * PERIOD];
  return {
    /** The line the breach opens along, from the last ring out. */
    line: [CORE.x + x * 0.72, CORE.y + z * 0.72, CORE.x + x * 1.62, CORE.y + z * 1.62] as const,
    update(dt: number, outside: number, held: number) {
      if (strain > 0 || outside > BURST.depth || held > BURST.patience) strain += dt;
    },
    reset() {
      strain = 0;
    },
    /** The width of the breach while it opens, else 0. */
    get gap() {
      const open = (strain - BURST.holds) / BURST.opens;
      return open > 0 && open < 1.2 ? BURST.width * (0.2 + 0.8 * clamp(open)) : 0;
    },
    /** How close the eye has come to the dam, from 0 to 1. */
    get watched() {
      const after = strain - BURST.holds - WATCH.stays;
      return smooth(strain / WATCH.comes) * smooth(1 - after / WATCH.leaves);
    },
    /** The flood's pace. */
    get pace() {
      const since = strain - BURST.holds;
      const slowed = smooth(since / 0.15) * smooth((WATCH.stays - since) / 0.6);
      return 1 - (1 - BURST.slow) * slowed;
    },
  };
}
