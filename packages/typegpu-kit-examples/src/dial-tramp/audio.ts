// The sound: each key's real pair of dialling tones, softened, over a tuned mallet and a rubber boing

import type { Sounds } from './dial.ts';
import { CALL } from './layout.ts';
import type { Caller } from './lcd.ts';

/** The standard's low and high tones in hertz, by row and by column of the keypad. */
const LOW = [697, 770, 852, 941] as const;
const HIGH = [1209, 1336, 1477] as const;
/** Row and column of each key, by index. */
const PLACE = [
  [3, 1],
  [0, 0],
  [0, 1],
  [0, 2],
  [1, 0],
  [1, 1],
  [1, 2],
  [2, 0],
  [2, 1],
  [2, 2],
  [3, 0],
  [3, 2],
] as const;
/** The mallet under each key, from a scale without a wrong note, in hertz. */
const NOTES = [
  261.6, 293.7, 329.6, 392, 440, 523.3, 587.3, 659.3, 784, 880, 220, 246.9, 130.8,
] as const;

/** The low note of each chord the crowd lands on, home at the last, in hertz. */
const CHORDS = [174.6, 196, 130.8] as const;

export function createAudio(): Sounds & {
  enabled: boolean;
  wake(): void;
  destroy(): void;
  readonly waiting: boolean;
} {
  let context: AudioContext | undefined;
  let out: AudioNode | undefined;
  /** When the last tones started, to keep a burst of them quiet. */
  let recent: number[] = [];
  /** Until when a chord covers the keys' own sounds. */
  let covered = 0;

  /** Starts sound, which browsers allow only after a touch. */
  const wake = () => {
    if (typeof AudioContext === 'undefined') return;
    if (!context) {
      context = new AudioContext();
      const limiter = context.createDynamicsCompressor();
      limiter.threshold.value = -16;
      limiter.ratio.value = 12;
      limiter.attack.value = 0.002;
      limiter.release.value = 0.16;
      const level = context.createGain();
      level.gain.value = 0.55;
      level.connect(limiter);
      limiter.connect(context.destination);
      out = level;
    }
    if (context.state === 'suspended') void context.resume();
  };

  const voice = (
    type: OscillatorType,
    from: number,
    to: number,
    peak: number,
    seconds: number,
    { delay = 0, attack = 0.005, filter = 0 } = {},
  ) => {
    if (!context || !out || !audio.enabled) return;
    const at = context.currentTime + delay;
    const oscillator = context.createOscillator();
    const gain = context.createGain();
    oscillator.type = type;
    oscillator.frequency.setValueAtTime(from, at);
    if (to !== from) oscillator.frequency.exponentialRampToValueAtTime(to, at + seconds * 0.8);
    gain.gain.setValueAtTime(0.0001, at);
    gain.gain.exponentialRampToValueAtTime(peak, at + attack);
    gain.gain.exponentialRampToValueAtTime(0.0001, at + seconds);
    if (filter > 0) {
      const band = context.createBiquadFilter();
      band.type = 'bandpass';
      band.frequency.value = filter;
      band.Q.value = 1.6;
      oscillator.connect(band).connect(gain);
    } else {
      oscillator.connect(gain);
    }
    gain.connect(out);
    oscillator.start(at);
    oscillator.stop(at + seconds + 0.02);
  };

  const words: Record<Caller, (loud: boolean) => void> = {
    sheep(loud) {
      // A bleat: a reedy tone shaken eleven times a second
      const base = loud ? 330 : 390;
      for (let k = 0; k < 5; k++) {
        voice('sawtooth', base * 1.06, base * 0.94, 0.1, 0.1, { delay: k * 0.085, filter: 1100 });
      }
    },
    ghost(loud) {
      voice('sine', loud ? 520 : 360, loud ? 250 : 420, 0.2, 0.6, { attack: 0.12 });
      voice('triangle', loud ? 524 : 364, loud ? 254 : 424, 0.06, 0.6, { attack: 0.12 });
    },
    cat(loud) {
      voice('sawtooth', loud ? 520 : 620, loud ? 880 : 780, 0.11, 0.2, { filter: 1500 });
      voice('sawtooth', loud ? 880 : 780, 420, 0.1, 0.34, { delay: 0.17, filter: 1300 });
    },
    heart(loud) {
      const notes = loud ? [523, 659, 784] : [392, 523];
      notes.forEach((note, k) => voice('triangle', note, note, 0.16, 0.3, { delay: k * 0.09 }));
    },
    alien(loud) {
      for (let k = 0; k < 4; k++) {
        const base = (loud ? 420 : 300) * [1, 1.5, 1.2, 1.9][k]!;
        voice('square', base, base * 1.4, 0.05, 0.09, { delay: k * 0.08, filter: 1400 });
      }
    },
  };

  const audio = {
    enabled: true,
    wake,
    /** Whether there is sound to be had, once somebody touches the page. */
    get waiting() {
      return typeof AudioContext !== 'undefined' && context?.state !== 'running';
    },
    key(key: number, strength: number) {
      if (!context) return;
      const now = context.currentTime;
      if (now < covered) return;
      recent = recent.filter((at) => now - at < 0.12);
      recent.push(now);
      const level = (0.35 + 0.65 * strength) / Math.sqrt(recent.length);
      const place = PLACE[key];
      if (place) {
        const [row, column] = place;
        voice('sine', LOW[row], LOW[row], 0.1 * level, 0.24, { attack: 0.008 });
        voice('sine', HIGH[column], HIGH[column], 0.055 * level, 0.2, { attack: 0.008 });
      }
      const note = NOTES[key]!;
      voice('sine', note, note, 0.3 * level, 0.7, { attack: 0.003 });
      voice('sine', note * 3.98, note * 3.98, 0.05 * level, 0.12, { attack: 0.002 });
      const deep = key === CALL ? 70 : 118;
      voice('sine', deep * 1.9, deep, 0.34 * level, key === CALL ? 0.5 : 0.22);
    },
    chord(step: number) {
      if (!context) return;
      covered = context.currentTime + 0.18;
      const root = CHORDS[step % CHORDS.length]!;
      [1, 1.5, 2, 2.52, 3, 4].forEach((share, k) => {
        voice('triangle', root * share, root * share, 0.13, 1.1, { delay: k * 0.008 });
      });
      voice('sine', 150, 48, 0.6, 0.45, { attack: 0.003 });
    },
    ring() {
      for (let k = 0; k < 6; k++) {
        voice('triangle', k % 2 ? 480 : 440, k % 2 ? 480 : 440, 0.12, 0.09, { delay: k * 0.065 });
      }
    },
    voice(who: Caller, loud: boolean) {
      words[who](loud);
    },
    hangUp() {
      for (const delay of [0, 0.22]) voice('sine', 425, 425, 0.12, 0.15, { delay });
    },
    destroy() {
      void context?.close();
      context = undefined;
      out = undefined;
    },
  };
  return audio;
}
