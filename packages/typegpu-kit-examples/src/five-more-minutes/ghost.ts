/** Where the touch dot takes hold: on Stop, in world space. */
const HOLD = [0.3, 0.27, 0.9] as const;
/** The way it pulls: up and towards the feet, along the slope the pointer drags on. */
const WAY = [-0.1, 0.2859, 0.953] as const;
/** The pull over time, in seconds and metres: it gains, loses ground to each heave, and wins. */
const PULL = [
  [0, 0],
  [0.32, 0.78],
  [0.98, 0.88],
  [1.12, 0.42],
  [1.5, 0.98],
  [1.92, 1.02],
  [2.06, 0.62],
  [2.45, 1.07],
  [3, 1.11],
  [9, 1.13],
] as const;
/** Seconds the alarm rings before the dot taps Stop, how long it presses, and when it takes hold. */
const TAPS = { at: 0.22, for: 0.3 };
const LATE = 0.62;

const pullAt = (t: number) => {
  const next = PULL.findIndex(([at]) => at > t);
  if (next < 1) return next === 0 ? 0 : PULL.at(-1)![1];
  const [from, a] = PULL[next - 1];
  const [to, b] = PULL[next];
  const s = (t - from) / (to - from);
  return a + (b - a) * s * s * (3 - 2 * s);
};

/**
 * The touch dot that shows what to do while nobody plays: it taps Stop, which the sleeper pulls from
 * under it, and then pulls the duvet by it.
 */
export function createGhost() {
  /** Seconds since it took hold, or undefined between pulls. */
  let t: number | undefined;
  let ringing = 0;
  const now = {
    at: [...HOLD] as [number, number, number],
    holds: false,
    starts: false,
    /** Whether its finger is on Stop, and whether it comes down this frame. */
    presses: false,
    taps: false,
  };

  return {
    now,

    /** Advances `dt` seconds. It pulls once the alarm `rings` and lets go as the duvet is `torn` from it. */
    update(dt: number, rings: boolean, torn: boolean) {
      now.starts = false;
      now.taps = false;
      if (t === undefined) {
        const before = ringing;
        ringing = rings && !torn ? ringing + dt : 0;
        now.taps = before < TAPS.at && ringing >= TAPS.at;
        now.presses = ringing >= TAPS.at && ringing < TAPS.at + TAPS.for;
        if (ringing > LATE) {
          t = 0;
          now.starts = true;
          now.presses = false;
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
      now.presses = false;
    },
  };
}
