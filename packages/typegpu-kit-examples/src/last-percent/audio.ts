import { clamp, smooth } from './day.ts';
import type { Cue } from './story.ts';

const LOUD = 0.55;
/** Seconds into the dawn when the rooster crows, and when birds start and stop. */
const CROW = 1.35;
const BIRDS = [0.5, 9] as const;
/** The rooster's call: seconds in, seconds long, and its pitch in hertz at both ends and the middle. */
const CALL = [
  [0, 0.13, 520, 640, 600],
  [0.18, 0.12, 600, 760, 700],
  [0.34, 0.3, 700, 980, 900],
  [0.68, 0.78, 900, 1010, 480],
] as const;

/** The day's sound, made on the spot: air, birds, crickets, the plug's clunk and a rooster. */
export function createAudio() {
  let context: AudioContext | undefined;
  let master: GainNode | undefined;
  let noise: AudioBuffer | undefined;
  /** Air that moves all day, and crickets that start at dusk. */
  let air: GainNode | undefined;
  let crickets: GainNode | undefined;
  let chirp = 0;
  let beat = 0;

  const tone = (
    type: OscillatorType,
    when: number,
    length: number,
    loud: number,
    from: number,
    to: number,
    middle?: number,
  ) => {
    const source = context!.createOscillator();
    const gain = context!.createGain();
    source.type = type;
    source.frequency.setValueAtTime(from, when);
    if (middle) source.frequency.exponentialRampToValueAtTime(middle, when + length * 0.4);
    source.frequency.exponentialRampToValueAtTime(to, when + length);
    gain.gain.setValueAtTime(0, when);
    gain.gain.linearRampToValueAtTime(loud, when + Math.min(0.025, length * 0.25));
    gain.gain.setValueAtTime(loud, when + length * 0.5);
    gain.gain.exponentialRampToValueAtTime(0.0001, when + length);
    source.connect(gain);
    source.start(when);
    source.stop(when + length);
    return gain;
  };

  const hiss = (when: number, length: number, loud: number, from: number, to: number) => {
    const source = context!.createBufferSource();
    const filter = context!.createBiquadFilter();
    const gain = context!.createGain();
    source.buffer = noise!;
    filter.type = 'bandpass';
    filter.frequency.setValueAtTime(from, when);
    filter.frequency.exponentialRampToValueAtTime(to, when + length);
    gain.gain.setValueAtTime(0, when);
    gain.gain.linearRampToValueAtTime(loud, when + length * 0.15);
    gain.gain.exponentialRampToValueAtTime(0.0001, when + length);
    source.connect(filter).connect(gain).connect(master!);
    source.start(when, Math.random());
    source.stop(when + length);
  };

  const ready = () => context !== undefined && context.state === 'running';

  const cues: Record<Cue, (now: number) => void> = {
    grab: (now) => hiss(now, 0.12, 0.25, 700, 1500),
    clunk: (now) => {
      tone('sine', now, 0.32, 0.95, 118, 44).connect(master!);
      tone('triangle', now, 0.07, 0.4, 410, 180).connect(master!);
      hiss(now, 0.06, 0.8, 2600, 900);
      hiss(now + 0.045, 0.05, 0.4, 3800, 1600);
    },
    pull: (now) => {
      hiss(now, 0.1, 0.5, 1200, 3200);
      tone('sine', now, 0.14, 0.4, 90, 190).connect(master!);
    },
    dawn: (now) => {
      // Four notes of a chord that open one after another
      [196, 246.9, 293.7, 392].forEach((pitch, i) =>
        tone('sine', now + 0.1 + i * 0.13, 2.4, 0.1, pitch, pitch).connect(master!),
      );
      const throat = context!.createBiquadFilter();
      throat.type = 'bandpass';
      throat.frequency.value = 1500;
      throat.Q.value = 1.1;
      throat.connect(master!);
      for (const [at, length, from, middle, to] of CALL) {
        tone('sawtooth', now + CROW + at, length, 0.28, from, to, middle).connect(throat);
      }
    },
    empty: (now) => tone('sine', now, 1.1, 0.16, 220, 146.8).connect(master!),
    out: (now) => {
      hiss(now, 0.03, 0.5, 3000, 1800);
      tone('sine', now, 0.5, 0.2, 130, 41).connect(master!);
    },
    burst: (now) => {
      for (let k = 0; k < 9; k++) hiss(now + k * 0.055, 0.05, 0.3 - k * 0.028, 1900, 900);
    },
    curtain: (now) => hiss(now, 0.55, 0.45, 900, 2400),
  };

  return {
    /** Starts the sound, from a press or a drag, where there is any. */
    wake() {
      if (typeof AudioContext === 'undefined') return;
      if (!context) {
        context = new AudioContext();
        const limiter = context.createDynamicsCompressor();
        limiter.threshold.value = -14;
        limiter.ratio.value = 12;
        master = context.createGain();
        master.gain.value = LOUD;
        master.connect(limiter).connect(context.destination);
        noise = context.createBuffer(1, context.sampleRate * 2, context.sampleRate);
        const samples = noise.getChannelData(0);
        for (let i = 0; i < samples.length; i++) samples[i] = Math.random() * 2 - 1;
        const wind = context.createBufferSource();
        const filter = context.createBiquadFilter();
        wind.buffer = noise;
        wind.loop = true;
        filter.type = 'lowpass';
        filter.frequency.value = 420;
        air = context.createGain();
        air.gain.value = 0;
        wind.connect(filter).connect(air).connect(master);
        wind.start();
        crickets = context.createGain();
        crickets.gain.value = 0;
        crickets.connect(master);
      }
      if (context.state === 'suspended') void context.resume();
    },

    cue(cue: Cue) {
      if (ready()) cues[cue](context!.currentTime);
    },

    /** Follows a frame at `charge`, `since` seconds after the plug went in and `empty` seconds at 1%. */
    follow(on: boolean, charge: number, since: number, empty: number) {
      if (!ready()) return;
      const now = context!.currentTime;
      master!.gain.setTargetAtTime(on ? LOUD : 0, now, 0.03);
      // The night holds its breath: the air stops at 1%
      const hush = 1 - smooth(0.6, 2, empty);
      air!.gain.setTargetAtTime((0.02 + 0.05 * smooth(0, 60, charge)) * hush, now, 0.2);
      crickets!.gain.setTargetAtTime(smooth(12, 4, charge) * hush * 0.05, now, 0.15);
      if (now > beat) {
        beat = now + 0.42;
        for (let k = 0; k < 3; k++) {
          tone('sine', now + k * 0.045, 0.035, 0.6, 4300, 4250).connect(crickets!);
        }
      }
      const singing = Math.max(
        smooth(35, 70, charge) * 0.35,
        since > BIRDS[0] && since < BIRDS[1] ? 1 : 0,
      );
      if (singing > 0.05 && now > chirp) {
        chirp = now + (0.12 + Math.random() * 0.6) / clamp(singing, 0.2, 1);
        const pitch = 2300 + Math.random() * 1900;
        const loud = 0.045 * singing;
        const bend = pitch * (0.75 + Math.random() * 0.6);
        tone('sine', now, 0.09, loud, pitch, bend).connect(master!);
        if (Math.random() > 0.4) tone('sine', now + 0.11, 0.07, loud, bend, pitch).connect(master!);
      }
    },

    destroy() {
      void context?.close();
      context = undefined;
    },
  };
}
