// The cat's voice and the board's clacks, made from a few oscillators and a second of noise

import type { Sound } from './game.ts';

const LEVEL = 0.5;
/** The throb of a trill and of a purr, a second. */
const THROB = 26;

export function createVoice() {
  let context: AudioContext | undefined;
  let out: GainNode | undefined;
  let hiss: AudioBuffer | undefined;
  let purring: { stop(): void } | undefined;
  let on = true;

  const envelope = (at: number, attack: number, length: number, level: number) => {
    const loud = context!.createGain();
    loud.gain.setValueAtTime(0, at);
    loud.gain.linearRampToValueAtTime(level, at + attack);
    loud.gain.setTargetAtTime(0, at + attack, length / 3);
    loud.connect(out!);
    return loud;
  };

  const tone = (
    type: OscillatorType,
    [from, to]: readonly [number, number],
    length: number,
    level: number,
    { delay = 0, attack = 0.005 } = {},
  ) => {
    const at = context!.currentTime + delay;
    const wave = context!.createOscillator();
    wave.type = type;
    wave.frequency.setValueAtTime(from, at);
    wave.frequency.exponentialRampToValueAtTime(to, at + length);
    wave.connect(envelope(at, attack, length, level));
    wave.start(at);
    wave.stop(at + attack + length * 2);
  };

  const noise = (pitch: number, length: number, level: number, delay = 0) => {
    const at = context!.currentTime + delay;
    const source = context!.createBufferSource();
    const band = context!.createBiquadFilter();
    source.buffer = hiss!;
    band.type = 'bandpass';
    band.frequency.value = pitch;
    band.Q.value = 0.8;
    source.connect(band).connect(envelope(at, 0.003, length, level));
    source.start(at, Math.random() * 0.5, length * 2);
  };

  /** A chirp in the throat, as a cat gives in passing: a rising buzz that throbs. */
  const trill = () => {
    const at = context!.currentTime;
    const high = 1 + Math.random() * 0.25;
    const length = 0.24;
    const throat = context!.createOscillator();
    const mouth = context!.createBiquadFilter();
    const throb = context!.createOscillator();
    const depth = context!.createGain();
    const beat = context!.createGain();
    throat.type = 'sawtooth';
    throat.frequency.setValueAtTime(330 * high, at);
    throat.frequency.exponentialRampToValueAtTime(610 * high, at + length);
    mouth.type = 'bandpass';
    mouth.frequency.setValueAtTime(900, at);
    mouth.frequency.linearRampToValueAtTime(1700, at + length);
    mouth.Q.value = 2.2;
    beat.gain.value = 0.55;
    depth.gain.value = 0.45;
    throb.frequency.value = THROB;
    throb.connect(depth).connect(beat.gain);
    throat
      .connect(mouth)
      .connect(beat)
      .connect(envelope(at, 0.03, length, 0.3));
    for (const wave of [throat, throb]) {
      wave.start(at);
      wave.stop(at + length * 2);
    }
  };

  const purr = () => {
    if (purring) return;
    const at = context!.currentTime;
    const source = context!.createBufferSource();
    const low = context!.createBiquadFilter();
    const beat = context!.createGain();
    const throb = context!.createOscillator();
    const depth = context!.createGain();
    const breath = context!.createOscillator();
    const breathing = context!.createGain();
    const loud = context!.createGain();
    source.buffer = hiss!;
    source.loop = true;
    low.type = 'lowpass';
    low.frequency.value = 240;
    beat.gain.value = 0.5;
    depth.gain.value = 0.5;
    throb.frequency.value = THROB;
    throb.connect(depth).connect(beat.gain);
    breath.frequency.value = 0.55;
    breathing.gain.value = 0.35;
    loud.gain.setValueAtTime(0, at);
    loud.gain.linearRampToValueAtTime(0.9, at + 0.8);
    breath.connect(breathing).connect(loud.gain);
    source.connect(low).connect(beat).connect(loud).connect(out!);
    const parts = [source, throb, breath];
    for (const part of parts) part.start(at);
    purring = {
      stop() {
        const now = context!.currentTime;
        breathing.gain.setTargetAtTime(0, now, 0.05);
        loud.gain.cancelScheduledValues(now);
        loud.gain.setTargetAtTime(0, now, 0.1);
        for (const part of parts) part.stop(now + 0.6);
        purring = undefined;
      },
    };
  };

  const play: Record<Sound, () => void> = {
    tick() {
      noise(2600, 0.03, 0.35);
      tone('sine', [190, 90], 0.09, 0.5, { delay: 0.09 });
      noise(900, 0.05, 0.3, 0.09);
    },
    flee: trill,
    land() {
      tone('sine', [130, 70], 0.06, 0.3);
      tone('sine', [120, 65], 0.06, 0.22, { delay: 0.07 });
    },
    press() {
      tone('triangle', [150, 75], 0.12, 0.5);
      noise(700, 0.05, 0.35);
    },
    slap() {
      noise(1500, 0.04, 0.6);
      tone('triangle', [170, 70], 0.14, 0.55);
      tone('sine', [500, 1500], 0.3, 0.1, { delay: 0.04 });
    },
    caught() {
      tone('sine', [784, 784], 0.35, 0.22);
      tone('sine', [1175, 1175], 0.6, 0.2, { delay: 0.12 });
      purr();
    },
    purr,
  };

  return {
    /** Opens the sound from a gesture, or wakes it. Does nothing where there is no Web Audio. */
    start() {
      if (context?.state === 'suspended') void context.resume();
      if (context || typeof AudioContext === 'undefined') return;
      context = new AudioContext();
      const limiter = context.createDynamicsCompressor();
      limiter.threshold.value = -10;
      limiter.ratio.value = 12;
      out = context.createGain();
      out.gain.value = on ? LEVEL : 0;
      out.connect(limiter).connect(context.destination);
      hiss = context.createBuffer(1, context.sampleRate, context.sampleRate);
      const samples = hiss.getChannelData(0);
      for (let i = 0; i < samples.length; i++) samples[i] = Math.random() * 2 - 1;
      void context.resume();
    },
    play(sound: Sound) {
      if (context?.state !== 'running') return;
      play[sound]();
    },
    /** Ends the purr, if there is one. */
    hush() {
      purring?.stop();
    },
    set(audible: boolean) {
      on = audible;
      if (context) out?.gain.setTargetAtTime(on ? LEVEL : 0, context.currentTime, 0.02);
    },
    destroy() {
      void context?.close();
      context = undefined;
      purring = undefined;
    },
  };
}
