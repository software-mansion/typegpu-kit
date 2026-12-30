/** Where the touch dot takes hold: on Stop, in world space. */
const HOLD = [0.3, 0.27, 0.9] as const;
/** The way it pulls: up and towards the feet, along the slope the pointer drags on. */
const WAY = [0.03, 0.2873, 0.9578] as const;
/** The pull over time, in seconds and metres: it gains, loses ground to each heave, and wins. */
const PULL = [
  [0, 0],
  [0.32, 0.78],
  [0.98, 0.88],
  [1.12, 0.42],
  [1.5, 1.04],
  [1.92, 1.1],
  [2.06, 0.62],
  [2.45, 1.36],
  [3, 1.5],
  [9, 1.55],
] as const;
/** Seconds the alarm rings before the dot comes. */
const LATE = 0.3;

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
  const now = { at: [...HOLD] as [number, number, number], holds: false, starts: false };

  return {
    now,

    /** Advances `dt` seconds. It pulls once the alarm `rings` and lets go as the duvet is `torn` from it. */
    update(dt: number, rings: boolean, torn: boolean) {
      now.starts = false;
      if (t === undefined) {
        ringing = rings && !torn ? ringing + dt : 0;
        if (ringing > LATE) {
          t = 0;
          now.starts = true;
        }
      } else {
        t += dt;
        if (torn) {
          t = undefined;
          ringing = 0;
        }
      }
      now.holds = t !== undefined;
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
