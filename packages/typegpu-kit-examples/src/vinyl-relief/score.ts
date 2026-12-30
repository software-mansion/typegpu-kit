// The tune, as plain data: what the terrain rises to and what the audio plays

/** Grooves on the side, each a turn of the record and four bars of the tune. */
export const TURNS = 8;
/** Eighth notes in a turn. */
export const EIGHTHS = 32;
export const COUNT = TURNS * EIGHTHS;
/** Seconds a turn lasts at speed 1: sixteen beats at 80 a minute. */
export const TURN_SECONDS = 12;

/** The melody's scale, D major pentatonic from D4, in hertz. */
const SCALE = [293.66, 329.63, 369.99, 440, 493.88, 587.33, 659.26, 739.99, 880, 987.77];

/** Bars of eight eighths: a digit is a step of the scale, `-` holds it and `.` rests. */
const VERSE = ['3-2-3-5-', '6-5-3---', '2-3-5-3-', '1---....'];
const ANSWER = ['3-2-3-5-', '6-7-8---', '7-6-5-3-', '5---....'];
const BRIDGE = ['8---7-5-', '6---5-3-', '5-6-7-9-', '8-----..'];
const CLIMB = ['0-1-2-3-', '2-3-4-5-', '4-5-6-7-', '9-------'];
const SONG = [VERSE, ANSWER, BRIDGE, ANSWER, CLIMB, BRIDGE, VERSE, CLIMB];

/** Each bar's chord: its bass note, then the notes above it, in hertz. */
const CHORDS = [
  [73.42, 220, 277.18, 369.99],
  [61.74, 220, 293.66, 369.99],
  [98, 196, 246.94, 369.99],
  [110, 196, 277.18, 329.63],
] as const;

/** Bars of drums in eighths: `k` a kick, `s` a snare. */
const BEATS = ['k..ks...', 'k.kks..k', '.k.ks.k.', 'k..s.ks.', 'k.k.s..s', '..kks.k.', 'k...s.ks'];

export interface Note {
  /** Eighths from the start of the side. */
  readonly at: number;
  readonly length: number;
  readonly pitch: number;
}

export interface Hit {
  readonly at: number;
  readonly drum: 'kick' | 'snare';
}

const cells = SONG.flatMap((phrase) => [...phrase.join('')]);

export const notes: readonly Note[] = cells.flatMap((cell, at) => {
  if (cell === '-' || cell === '.') return [];
  let length = 1;
  while (cells[at + length] === '-') length++;
  return [{ at, length, pitch: SCALE[Number(cell)]! }];
});

export const hits: readonly Hit[] = Array.from({ length: COUNT }, (_, at) => {
  const drum = BEATS[(at >> 3) % BEATS.length]![at % 8];
  return drum === 'k' || drum === 's'
    ? [{ at, drum: drum === 'k' ? 'kick' : 'snare' } as const]
    : [];
}).flat();

/** The chord of the bar at eighth `at`. */
export const chordAt = (at: number) => CHORDS[(at >> 3) % CHORDS.length]!;

/**
 * The road's height at each eighth from 0 to 1, by the pitch sounding there, and whether the next
 * eighth holds the same note. A rest is at sea level.
 */
export const heights: readonly (readonly [height: number, held: number])[] = (() => {
  let step = -1;
  return cells.map((cell, i) => {
    if (cell === '.') step = -1;
    else if (cell !== '-') step = Number(cell);
    return [step < 0 ? 0 : 0.18 + (step / 9) * 0.82, cells[i + 1] === '-' ? 1 : 0] as const;
  });
})();

/** The road's height at `turns` into the side, as `land.ts` has it. */
export function heightAt(turns: number) {
  const eighth = turns * EIGHTHS;
  const i = Math.floor(eighth);
  const t = eighth - i;
  const [from, held] = heights[i] ?? [0, 1];
  const to = heights[i + 1]?.[0] ?? 0;
  const dip = (1 - held) * DIP * Math.sin(Math.PI * t) ** 2 * Math.min(from, to);
  return from + (to - from) * t * t * (3 - 2 * t) - dip;
}

/** The road's share of the land's height at the loudest note. */
export const ROAD_SHARE = 0.55;

/** How far the road drops between two notes, as a share of the lower one. */
export const DIP = 0.5;
