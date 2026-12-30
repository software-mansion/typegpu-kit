// What is said: one score that the waveform, the canyon, the rain, the captions and the synthesized
// voice all read. Pure data and maths, without a GPU.

/** Seconds the message takes at 1×. The bubble says 4:37, as they always do. */
export const DURATION = 6;
/** What the bubble says, in seconds. */
export const CLAIMED = 277;

/** A mouth shape: the first three formants in hertz. */
export type Vowel = keyof typeof VOWELS;

export const VOWELS = {
  a: [800, 1250, 2700],
  e: [530, 1850, 2550],
  i: [300, 2350, 3050],
  o: [480, 900, 2500],
  u: [340, 850, 2350],
  uh: [600, 1200, 2450],
  m: [260, 1050, 2200],
} as const;

export interface Syllable {
  /** Where it starts and how long it lasts, as shares of the message. */
  readonly at: number;
  readonly long: number;
  readonly loud: number;
  /** Pitch at its start and end, in semitones over the speaker's rest. */
  readonly pitch: readonly [number, number];
  readonly vowel: Vowel;
  /** Breath before the vowel, such as an s or an h. */
  readonly breath?: number;
}

export interface Word {
  readonly text: string;
  /** Its middle and the capitals' height on the rock face, in world units. */
  readonly at: number;
  readonly tall: number;
  /** How high it stands on the face, a share of it. */
  readonly high: number;
  readonly said: number;
}

const say = (
  at: number,
  long: number,
  loud: number,
  pitch: readonly [number, number],
  vowel: Vowel,
  breath = 0,
): Syllable => ({ at, long, loud, pitch, vowel, breath });

export const SCORE: readonly Syllable[] = [
  // hi love
  say(0.01, 0.045, 0.46, [5, 9], 'a', 0.6),
  say(0.065, 0.06, 0.34, [6, 2], 'uh'),
  // erm
  say(0.155, 0.05, 0.17, [-1, -2], 'm'),
  // so LINDA
  say(0.235, 0.035, 0.42, [2, 3], 'o', 0.7),
  say(0.285, 0.055, 0.9, [9, 12], 'i'),
  say(0.345, 0.05, 0.72, [8, 3], 'a'),
  // hahaha
  say(0.43, 0.026, 0.62, [10, 8], 'a', 1),
  say(0.466, 0.026, 0.56, [9, 7], 'a', 1),
  say(0.502, 0.026, 0.6, [8, 6], 'a', 1),
  say(0.538, 0.026, 0.4, [7, 4], 'a', 1),
  // a pause to remember what the question was, then ANYWAY
  say(0.7, 0.05, 0.78, [4, 7], 'e'),
  say(0.755, 0.045, 1, [10, 11], 'i'),
  say(0.805, 0.06, 0.88, [9, 2], 'e'),
  // seven.
  say(0.925, 0.028, 0.24, [1, 1], 'e', 0.9),
  say(0.957, 0.028, 0.16, [0, -4], 'uh'),
];

export const WORDS = {
  hi: { text: 'hi love', at: 0.055, tall: 0.41, high: 0.64, said: 0.02 },
  erm: { text: 'erm', at: 0.19, tall: 0.31, high: 0.27, said: 0.155 },
  linda: { text: 'so LINDA', at: 0.325, tall: 0.36, high: 0.7, said: 0.24 },
  laugh: { text: 'hahaha', at: 0.38, tall: 0.32, high: 0.2, said: 0.43 },
  anyway: { text: 'ANYWAY', at: 0.54, tall: 0.5, high: 0.54, said: 0.7 },
  seven: { text: 'seven.', at: 0.925, tall: 0.5, high: 0.52, said: 0.925 },
} as const satisfies Record<string, Word>;

/** The syllable sounding at `s`, a share of the message, if one is. */
export function soundingAt(s: number): Syllable | undefined {
  return SCORE.find(({ at, long }) => s >= at && s < at + long);
}

/** How loud the voice is at `s`: a syllable swells and falls, and a pause is silent. */
export function loudnessAt(s: number): number {
  let loud = 0;
  for (const { at, long, loud: peak } of SCORE) {
    const t = (s - at) / long;
    if (t > -0.35 && t < 1.35) {
      const swell = Math.cos((Math.min(Math.max(t, -0.35), 1.35) - 0.5) * (Math.PI / 1.7));
      loud = Math.max(loud, peak * Math.sqrt(Math.max(swell, 0)));
    }
  }
  return loud;
}

/** Bars in the waveform. */
export const BARS = 30;

/** Each bar's height, 0 to 1: the loudest moment of its share of the message. */
export function waveform(): number[] {
  return Array.from({ length: BARS }, (_, bar) => {
    let peak = 0;
    for (let i = 0; i < 8; i++) peak = Math.max(peak, loudnessAt((bar + (i + 0.5) / 8) / BARS));
    return Math.max(peak, 0.07 + 0.03 * ((bar * 7) % 3));
  });
}

/** Minutes and seconds the message shows at `s`. */
export function stamp(s: number): string {
  const seconds = Math.round(s * CLAIMED);
  return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}`;
}
