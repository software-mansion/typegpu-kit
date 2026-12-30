import { clock } from '@typegpu/kit';

/** Where the touch dot takes hold: on Stop, in world space. */
const HOLD = [0.3, 0.27, 0.9] as const;
/** The way it pulls: up and towards the feet, along the slope the pointer drags on. */
const WAY = [0.03, 0.2873, 0.9578] as const;
/** The pull over time, in seconds and metres: it gains, loses ground to a heave, and wins. */
const PULL = [
  [0, 0],
  [0.4, 0.62],
  [1.05, 0.76],
  [1.45, 0.52],
  [2.05, 0.94],
  [2.4, 0.76],
  [3.0, 1.24],
  [9, 1.3],
] as const;
/** Seconds the alarm rings before the dot comes, and it holds on after the duvet is free. */
const LATE = 0.35;
const AFTER = 0.6;

const pullAt = (t: number) => {
  const next = PULL.findIndex(([at]) => at > t);
  if (next < 1) return next === 0 ? 0 : PULL.at(-1)![1];
  const [from, a] = PULL[next - 1];
  const [to, b] = PULL[next];
  const s = (t - from) / (to - from);
  return a + (b - a) * s * s * (3 - 2 * s);
};

/** The touch dot that shows what to do while nobody plays: it pulls the duvet by the Stop button. */
export function createGhost() {
  /** Seconds since it took hold, or undefined between pulls. */
  let t: number | undefined;
  let ringing = LATE;
  let free = 0;
  const now = { at: [...HOLD] as [number, number, number], holds: false, starts: false, shown: 0 };

  return {
    now,

    /** Advances `dt` seconds. It pulls while `rings` and lets go once the duvet is `off`. */
    update(dt: number, rings: boolean, off: boolean) {
      now.starts = false;
      if (t === undefined) {
        ringing = rings && !off ? ringing + dt : 0;
        if (ringing > LATE) {
          t = 0;
          free = 0;
          now.starts = true;
        }
      } else {
        t += dt;
        free = off ? free + dt : 0;
        if (free > AFTER) {
          t = undefined;
          ringing = 0;
        }
      }
      now.holds = t !== undefined;
      now.shown += ((now.holds ? 1 : 0) - now.shown) * clock.ease(dt, now.holds ? 30 : 9);
      const pull = t === undefined ? undefined : pullAt(t);
      if (pull === undefined) return;
      for (let k = 0; k < 3; k++) now.at[k] = HOLD[k] + WAY[k] * pull;
    },

    /** Lets go for a hand that has taken over. */
    leave() {
      t = undefined;
      ringing = 0;
      now.holds = false;
    },
  };
}
