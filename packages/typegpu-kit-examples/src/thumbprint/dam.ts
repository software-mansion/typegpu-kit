// The dam round the last ring: how long the flood has leaned on it, and how it gives way

import { CORE, PERIOD } from './grid.ts';
import { clamp, smooth } from './flight.ts';
import { DAM } from './water.ts';

/**
 * No flood gets to the dam before `soonest`, and one leans on it for good after `sure` seconds. The
 * dam gives way once `depth` of water has leaned on it for `holds` seconds, or after `patience` for
 * a flood that found no way in, and `leaks` through a `crack` just before. The breach opens to `width` in `opens` seconds, and the flood
 * runs at `slow` of its pace while the eye is on it.
 */
const BURST = {
  soonest: 1.6,
  sure: 0.12,
  leaks: 0.16,
  depth: 0.1,
  holds: 0.95,
  patience: 8.5,
  opens: 0.55,
  crack: 0.065,
  width: 0.25,
  slow: 0.55,
};
/** Seconds the eye takes to come down to the dam, stays after the breach, and leaves. */
const WATCH = { comes: 0.9, stays: 1.35, leaves: 1.3 };

export type Dam = ReturnType<typeof createDam>;

export function createDam() {
  let strain = 0;
  const [x, z] = [Math.cos(DAM.angle) * PERIOD, Math.sin(DAM.angle) * PERIOD];
  return {
    /** The line the breach opens along, from the last ring out. */
    line: [CORE.x + x * 0.72, CORE.y + z * 0.72, CORE.x + x * 1.62, CORE.y + z * 1.62] as const,
    /** Leans `outside` depth of water on it for `dt` seconds. Once it breaks, it breaks. */
    update(dt: number, outside: number, held: number) {
      // The last print's water may still be on its way from the gauge
      if (held < BURST.soonest) return;
      if (strain > BURST.holds) strain += dt;
      else if (strain > BURST.sure || outside > BURST.depth || held > BURST.patience) strain += dt;
      else strain = 0;
    },
    reset() {
      strain = 0;
    },
    /** How far the wall has cracked, until the breach takes the crack with it. */
    get cracked() {
      return clamp(strain / BURST.holds) * clamp(1 - (strain - BURST.holds) / 0.15);
    },
    /** Seconds since the dam gave way, below 0 before it. */
    get broken() {
      return strain - BURST.holds;
    },
    /** The width of the breach while it opens, else 0. */
    get gap() {
      const open = (strain - BURST.holds) / BURST.opens;
      if (open <= 0 && strain > BURST.holds - BURST.leaks) return BURST.crack;
      return open > 0 && open < 1.2 ? BURST.width * (0.15 + 0.85 * clamp(open)) : 0;
    },
    /** How close the eye has come to the dam, from 0 to 1. */
    get watched() {
      const after = strain - BURST.holds - WATCH.stays;
      return smooth(strain / WATCH.comes) * smooth(1 - after / WATCH.leaves);
    },
    /** The share of the spray that rises: little at first, for the fall itself to show. */
    get spray() {
      return strain > 0 ? 0.12 + 0.6 * smooth((strain - BURST.holds - 0.45) / 0.8) : 0.7;
    },
    /** How far the breach throws the view about, in world units. */
    get shake() {
      const since = strain - BURST.holds;
      return since > 0 && since < 1 ? 0.016 * Math.exp(-since * 6) : 0;
    },
    /** The flood's pace. */
    get pace() {
      const since = strain - BURST.holds;
      const slowed = smooth(since / 0.15) * smooth((WATCH.stays - since) / 0.6);
      return 1 - (1 - BURST.slow) * slowed;
    },
  };
}
