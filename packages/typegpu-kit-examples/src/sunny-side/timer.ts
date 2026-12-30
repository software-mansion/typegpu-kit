/** Heights of the sun over the floor: under the horizon, at each kind of egg, and past them. */
export const SUN = { night: -0.05, runny: 0.02, soft: 0.085, medium: 0.17, hard: 0.36, burnt: 0.62 };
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
const LOOP = { noon: 7, lift: 8.6, crack: 12.2, dark: 14, end: 16.2 };
/** Seconds without a hand on the egg before the loop goes on. */
const REST = 1.6;
/** Seconds in which a broken yolk runs out, and in which its light dies. */
const BREAK = { run: 1.8, dies: 6.5 };

const clamp01 = (x: number) => Math.min(1, Math.max(0, x));
const smooth = (a: number, b: number, x: number) => {
  const t = clamp01((x - a) / (b - a));
  return t * t * (3 - 2 * t);
};
const mix = (a: number, b: number, t: number) => a + (b - a) * t;

/** The sun's height at `t` seconds of the loop: slow while it is low, where the colours are. */
const sunIn = (t: number) => {
  if (t < LOOP.noon) return mix(0.012, SUN.hard, (t / LOOP.noon) ** 1.7);
  if (t < LOOP.lift + 1.8) return SUN.hard;
  if (t < LOOP.crack) return mix(SUN.hard, SUN.night, smooth(LOOP.lift + 1.8, LOOP.crack, t));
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
  let sun = sunIn(t);
  let held: number | undefined;
  let grabbed = { y: 0, sun: 0 };
  let resting = Infinity;
  let broken: number | undefined;
  /** An egg without a yolk waits for the spatula. */
  let spent = false;
  let spatter = 0;
  /** Counts eggs, so whatever ran out of the last one can be wiped away. */
  let egg = 0;

  /** Moves the loop to where it would have the sun at this height. */
  const rejoin = () => {
    if (sun > SUN.hard) {
      t = LOOP.lift - 0.4;
      return;
    }
    let best = 0;
    for (let s = 0; s < LOOP.noon; s += 0.05) {
      if (Math.abs(sunIn(s) - sun) < Math.abs(sunIn(best) - sun)) best = s;
    }
    t = best;
  };

  return {
    /** Takes the sun by hand at `y` down the screen, or moves it. */
    drag(y: number, start: boolean) {
      if (broken !== undefined || (t > LOOP.lift && resting > REST)) {
        if (!start) return;
        broken = undefined;
        spent = false;
        egg++;
        t = 0;
        sun = Math.max(sun, 0);
      }
      if (start || held === undefined) {
        grabbed = { y, sun };
      }
      held = Math.min(SUN.burnt, Math.max(-0.06, grabbed.sun + (grabbed.y - y) * 0.95));
      resting = 0;
    },

    letGo() {
      if (held === undefined) return;
      held = undefined;
      resting = 0;
    },

    /** Breaks the yolk. */
    pierce() {
      if (broken !== undefined || (t > LOOP.lift && t < LOOP.end)) return;
      broken = 0;
      held = undefined;
    },

    /** Oil spits for a moment. */
    spit() {
      spatter = 1;
    },

    update(dt: number) {
      spatter = Math.max(0, spatter - dt * 0.8);
      if (broken !== undefined) {
        broken += dt;
        sun = mix(sun, SUN.night - 0.07, 1 - Math.exp(-dt * 0.95));
        if (broken > BREAK.dies) {
          broken = undefined;
          resting = Infinity;
          spent = true;
          t = LOOP.lift + 1.2;
        }
      } else if (held !== undefined || resting < REST) {
        if (held === undefined) resting += dt;
        sun += ((held ?? sun) - sun) * (1 - Math.exp(-dt * 9));
        if (held === undefined && resting >= REST) {
          resting = Infinity;
          rejoin();
        }
      } else {
        const before = t;
        t += dt;
        if (before < LOOP.crack && t >= LOOP.crack) {
          egg++;
          spent = false;
        }
        if (t >= LOOP.end) t -= LOOP.end;
        sun += ((spent ? SUN.night : sunIn(t)) - sun) * (1 - Math.exp(-dt * 8));
      }

      const free = broken === undefined && resting > REST;
      const lifting = free && t < LOOP.crack ? clamp01((t - LOOP.lift) / (LOOP.crack - LOOP.lift)) : 0;
      const cracking = free && t >= LOOP.crack ? t - LOOP.crack : -1;
      const landed = cracking < 0 ? 1 : cracking - 0.75;
      return {
        sun,
        egg,
        /** How far through the lift, from 0 for none to 1. */
        lifting,
        /** Seconds since the shells came, or -1. */
        cracking,
        /** How far the white has run. */
        spread: cracking < 0 ? 1 : 0.44 + 0.56 * clamp01((1 - Math.exp(-Math.max(0, landed) * 1.9)) * 1.02),
        gone: cracking >= 0 && landed < 0,
        whole: spent ? 0 : broken === undefined ? 1 : 1 - smooth(0.15, BREAK.run, broken),
        wound: broken === undefined ? 0 : smooth(0, 0.25, broken) * (1 - smooth(BREAK.run * 0.75, BREAK.run, broken)),
        /** Heat of what ran out. */
        heat: spent ? 0.25 : broken === undefined ? 0 : 1 - 0.75 * smooth(2.5, BREAK.dies, broken),
        venus: smooth(0.42, 0.58, sun),
        spit: Math.min(1, 0.25 + spatter + (sun > SUN.medium ? 0.25 : 0)),
        broken: spent || broken !== undefined,
      };
    },
  };
}

export type Moment = ReturnType<ReturnType<typeof createTimer>['update']>;
