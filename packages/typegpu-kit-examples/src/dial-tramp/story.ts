// The idle loop's timetable, in seconds: when the ball lands where, and when the crowd joins in

/** The numbers dialled, one a loop, and whom each reaches. Each begins where the ball waits. */
export const NUMBERS = [
  [5, 5, 5, 2, 4, 6, 8],
  [5, 5, 1, 9, 3, 7, 0],
  [5, 5, 2, 6, 8, 4, 2],
  [5, 5, 8, 0, 9, 6, 3],
] as const;

/** When the waiting ball is let go, and when it leaves the fabric after that. */
export const THROW = 0.32;
export const LEAVES = THROW + 0.1;
/** Where the dialling ball lands next, the last on the call key. */
export const LANDINGS = [1.55, 2.2, 2.72, 3.24, 3.76, 4.28, 5.2] as const;
/** The crowd's landings: the first of a wave, the gap between two keys, then all at once. */
export const CROWD = { first: 7.35, gap: 0.062, all: 8.85 };
/** The dialling ball leaves the call key for the last time, and lands where it began. */
export const BACK = { leaves: 9.27, lands: 10.45 };
export const LOOP = 10.85;

/** The slow moments: around each, how much of real time passes, and how long before and after. */
const SLOW = [
  { at: LANDINGS[0], pace: 0.25, before: 0.03, after: 0.18 },
  { at: CROWD.all, pace: 0.2, before: 0.05, after: 0.14 },
] as const;

export const mix = (a: number, b: number, t: number) => a + (b - a) * t;
/** Eases from 0 at `from` to 1 at `to`. */
export const smooth = (from: number, to: number, x: number) => {
  const t = Math.min(Math.max((x - from) / (to - from), 0), 1);
  return t * t * (3 - 2 * t);
};

/** How much of real time passes at `time`. */
export function paceAt(time: number): number {
  let pace = 1;
  for (const { at, pace: slow, before, after } of SLOW) {
    const near = smooth(at - before - 0.05, at - before, time);
    const past = smooth(at + after, at + after + 0.1, time);
    pace = Math.min(pace, mix(1, slow, near * (1 - past)));
  }
  return pace;
}
