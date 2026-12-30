/** Heights of the sun over the floor: under the horizon, at each kind of egg, and past them. */
export const SUN = {
  night: -0.04,
  runny: 0.02,
  soft: 0.085,
  medium: 0.17,
  hard: 0.36,
  burnt: 0.62,
};
const MARKS = [
  { sun: SUN.night, minutes: 0, word: 'raw' },
  { sun: SUN.runny, minutes: 3, word: 'runny' },
  { sun: SUN.soft, minutes: 5, word: 'soft' },
  { sun: SUN.medium, minutes: 7, word: 'medium' },
  { sun: SUN.hard, minutes: 11, word: 'hard' },
  { sun: 0.47, minutes: 14, word: 'burnt' },
  { sun: SUN.burnt, minutes: 20, word: 'Venus' },
] as const;

/** Seconds of the loop that runs by itself, and where in it each scene starts. */
const LOOP = { noon: 5.4, lift: 5.7, sets: 7.1, crack: 9, set: 9.2, dark: 10.2, end: 11.8 };
/** Seconds without a hand on the egg before the loop goes on. */
const REST = 1.6;
/** Seconds in which a cracked egg has run as far as it will. */
const SETTLED = 4.4;
/** Seconds after the shells come that the egg lands, and that its yolk can break. */
export const LANDS = 0.75;
const READY = 1.3;
/** Seconds in which what is left of a broken egg clears for a new one. */
const CLEARS = 0.3;
/** Share of the lift in which the blade is still on its way, and turns back for a hand. */
const COMING = 0.5;
/** Seconds in which a broken yolk runs out, and in which its light dies. */
const BREAK = { run: 1.8, dies: 4.6 };

export const clamp01 = (x: number) => Math.min(1, Math.max(0, x));
export const smooth = (a: number, b: number, x: number) => {
  const t = clamp01((x - a) / (b - a));
  return t * t * (3 - 2 * t);
};
export const mix = (a: number, b: number, t: number) => a + (b - a) * t;

/** The sun's height at `t` seconds of the loop, which leaves the egg at `noon`. */
const sunIn = (t: number, noon: number) => {
  if (t < LOOP.noon) return mix(0.012, SUN.hard, (t / LOOP.noon) ** 1.4);
  if (t < LOOP.sets) return noon;
  if (t < LOOP.set) return mix(noon, SUN.night, smooth(LOOP.sets, LOOP.set, t));
  return mix(SUN.night, 0.012, smooth(LOOP.dark - 1, LOOP.end + 0.2, t));
};

/** Minutes on the egg timer for a sun at `sun`, and the word for that egg. */
export function reading(sun: number) {
  let k = 1;
  while (k < MARKS.length - 1 && sun > MARKS[k]!.sun) k++;
  const from = MARKS[k - 1]!;
  const to = MARKS[k]!;
  const minutes = mix(from.minutes, to.minutes, clamp01((sun - from.sun) / (to.sun - from.sun)));
  const nearest = MARKS.reduce((a, b) =>
    Math.abs(b.minutes - minutes) < Math.abs(a.minutes - minutes) ? b : a,
  );
  const seconds = Math.round(minutes * 12) * 5;
  const time = `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}`;
  return { time, word: nearest.word };
}

/** What the timer decides, without a GPU: the loop, the hand that drags the sun, the broken yolk. */
export function createTimer() {
  let t = 0.6;
  let noon: number = SUN.hard;
  let sun = sunIn(t, noon);
  let held = false;
  /** Where the hand last left the sun. */
  let goal = sun;
  let grabbed = { y: 0, sun: 0 };
  let resting = Infinity;
  let broken: number | undefined;
  /** An egg without a yolk waits for the spatula. */
  let spent = false;
  let spatter = 0;
  /** Counts eggs, so whatever ran out of the last one can be wiped away. */
  let egg = 0;
  /** Seconds since the shells came for this egg, or -1 once it has long landed. */
  let cracked = -1;
  let lifting = 0;
  /** Whether this egg was cracked onto what was left of the last. */
  let leftover = false;
  /** Whether a hand has set this egg, which then breaks only by hand. */
  let handled = false;

  const crack = () => {
    egg++;
    cracked = 0;
    spent = false;
    broken = undefined;
    noon = SUN.hard;
    leftover = false;
    handled = false;
  };

  /** Moves the loop to where it would have the sun at this height. */
  const rejoin = () => {
    if (sun > SUN.hard) {
      // Burnt it stays, until the spatula has it
      noon = sun;
      t = LOOP.noon;
      return;
    }
    noon = SUN.hard;
    let best = 0;
    for (let s = 0; s < LOOP.noon; s += 0.05) {
      if (Math.abs(sunIn(s, noon) - sun) < Math.abs(sunIn(best, noon) - sun)) best = s;
    }
    t = best;
  };

  return {
    /** Takes the sun by hand at `y` down the screen, or moves it. */
    drag(y: number, start: boolean) {
      if (broken !== undefined || spent) {
        if (!start) return;
        crack();
        leftover = true;
      }
      if (start || !held) {
        grabbed = { y, sun };
      }
      held = true;
      handled = true;
      goal = Math.min(SUN.burnt, Math.max(-0.06, grabbed.sun + (grabbed.y - y) * 0.95));
      resting = 0;
    },

    letGo() {
      if (!held) return;
      held = false;
      resting = 0;
    },

    /** Breaks the yolk, if there is a whole one to break. */
    pierce() {
      const ready = cracked < 0 || cracked > READY;
      if (broken !== undefined || spent || lifting > COMING || !ready) return false;
      broken = 0;
      held = false;
      return true;
    },

    /** Oil spits for a moment. */
    spit() {
      spatter = 1;
    },

    update(dt: number) {
      spatter = Math.max(0, spatter - dt * 0.8);
      if (cracked >= 0) cracked += dt;
      if (cracked > SETTLED) cracked = -1;
      if (broken !== undefined) {
        broken += dt;
        sun = mix(sun, SUN.night - 0.02, 1 - Math.exp(-dt * 0.8));
        if (broken > BREAK.dies) {
          broken = undefined;
          resting = Infinity;
          spent = true;
          t = LOOP.lift;
        }
      } else if (held || resting < REST) {
        if (!held) resting += dt;
        sun += (goal - sun) * (1 - Math.exp(-dt * 9));
        if (!held && resting >= REST) {
          resting = Infinity;
          rejoin();
        }
      } else {
        const before = t;
        t += dt;
        if (before < LOOP.crack && t >= LOOP.crack) crack();
        // The first egg goes wrong by itself, and every second one after it
        if (egg % 2 === 0 && !handled && before < LOOP.noon && t >= LOOP.noon) broken = 0;
        if (t >= LOOP.end) t -= LOOP.end;
        sun += ((spent ? SUN.night : sunIn(t, noon)) - sun) * (1 - Math.exp(-dt * 8));
      }

      const free = broken === undefined && resting > REST;
      const clearing = leftover && cracked >= 0 && cracked < CLEARS ? 1 - cracked / CLEARS : 0;
      if (cracked >= 0) lifting = leftover ? Math.max(0, lifting - dt * 3) : 0;
      else if (free) lifting = clamp01((t - LOOP.lift) / (LOOP.crack - LOOP.lift));
      // A hand on the egg makes the spatula put it back
      else lifting = Math.max(0, lifting - dt * 0.9);
      const landed = cracked < 0 ? 1 : cracked - LANDS;
      return {
        sun,
        egg: clearing > 0 ? egg - 1 : egg,
        /** How far through the lift, from 0 for none to 1. */
        lifting,
        /** Seconds since the shells came, or -1. */
        cracking: cracked,
        /** How far the white has run. */
        spread:
          cracked < 0
            ? 1
            : clearing > 0
              ? clearing
              : 0.44 + 0.56 * clamp01((1 - Math.exp(-Math.max(0, landed) * 1.9)) * 1.02),
        gone: cracked >= 0 && landed < 0 && clearing === 0,
        whole:
          spent || clearing > 0
            ? 0
            : broken === undefined
              ? 1
              : 1 - smooth(0.15, BREAK.run, broken),
        wound:
          broken === undefined
            ? 0
            : smooth(0, 0.25, broken) * (1 - smooth(BREAK.run * 0.75, BREAK.run, broken)),
        /** Heat of what ran out. */
        heat: spent
          ? 0.25 * (1 - smooth(0.8, 1, lifting))
          : clearing > 0
            ? 0.25 * clearing
            : broken === undefined
              ? 0
              : 1 - 0.75 * smooth(2.5, BREAK.dies, broken),
        venus: smooth(0.42, 0.62, sun),
        spit: Math.min(1, 0.25 + spatter + (sun > SUN.medium ? 0.25 : 0)),
        broken: spent || broken !== undefined,
        /** Whether anything still runs. */
        runs: broken !== undefined,
      };
    },
  };
}

export type Moment = ReturnType<ReturnType<typeof createTimer>['update']>;
