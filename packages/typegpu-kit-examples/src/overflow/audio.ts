// Water, keys and glass, made with Web Audio on the first touch

import type { Sound } from './director.ts';

/** Makes the sound, silent until `wake`, and forever where there is no Web Audio. */
export function createAudio() {
  let context: AudioContext | undefined;
  let master: GainNode | undefined;
  let stream: { gain: GainNode; filter: BiquadFilterNode } | undefined;
  let hiss: AudioBuffer | undefined;
  let volume = 1;
  /** When the next bubble may sound. */
  let bubble = 0;

  /** A tone that slides from one pitch to another and dies away. */
  const tone = (pitch: readonly [number, number], length: number, loud: number, wait = 0) => {
    if (!context || !master) return;
    const start = context.currentTime + wait;
    const voice = context.createOscillator();
    const gain = context.createGain();
    voice.frequency.setValueAtTime(pitch[0], start);
    voice.frequency.exponentialRampToValueAtTime(pitch[1], start + length * 0.8);
    gain.gain.setValueAtTime(0, start);
    gain.gain.linearRampToValueAtTime(loud, start + 0.006);
    gain.gain.exponentialRampToValueAtTime(1e-3, start + length);
    voice.connect(gain).connect(master);
    voice.start(start);
    voice.stop(start + length);
  };

  /** A short breath of filtered noise. */
  const breath = (pitch: readonly [number, number], length: number, loud: number, soft: number) => {
    if (!context || !master || !hiss) return;
    const start = context.currentTime;
    const air = context.createBufferSource();
    const filter = context.createBiquadFilter();
    const gain = context.createGain();
    air.buffer = hiss;
    filter.type = 'bandpass';
    filter.Q.value = 0.9;
    filter.frequency.setValueAtTime(pitch[0], start);
    filter.frequency.exponentialRampToValueAtTime(pitch[1], start + length);
    gain.gain.setValueAtTime(0, start);
    gain.gain.linearRampToValueAtTime(loud, start + length * soft);
    gain.gain.linearRampToValueAtTime(0, start + length);
    air.connect(filter).connect(gain).connect(master);
    air.start(start, Math.random());
    air.stop(start + length);
  };

  const sounds: Record<Sound, () => void> = {
    key: () => breath([2600, 1500], 0.035, 0.22, 0.08),
    plop() {
      const pitch = 300 + Math.random() * 160;
      tone([pitch, pitch * 2.3], 0.13, 0.2);
      tone([pitch * 1.7, pitch * 3.2], 0.09, 0.08, 0.07);
    },
    spill: () => breath([260, 900], 1.6, 0.32, 0.4),
    click: () => breath([1500, 1200], 0.03, 0.25, 0.1),
    glass() {
      for (const [i, pitch] of [2093, 3322, 4710].entries()) {
        tone([pitch, pitch * 0.998], 0.7 - i * 0.15, 0.05);
      }
    },
    whoosh: () => breath([300, 1100], 1.4, 0.4, 0.5),
  };

  return {
    /** Starts the audio. Call it from a press or a key, which browsers ask for. */
    wake() {
      if (typeof AudioContext === 'undefined') return;
      if (context) {
        if (context.state === 'suspended') void context.resume();
        return;
      }
      context = new AudioContext();
      master = context.createGain();
      master.gain.value = volume;
      const limiter = context.createDynamicsCompressor();
      limiter.threshold.value = -14;
      limiter.ratio.value = 12;
      master.connect(limiter).connect(context.destination);

      const { sampleRate } = context;
      hiss = context.createBuffer(1, sampleRate * 3, sampleRate);
      const samples = hiss.getChannelData(0);
      for (let i = 0; i < samples.length; i++) samples[i] = Math.random() * 2 - 1;
      const running = context.createBufferSource();
      running.buffer = hiss;
      running.loop = true;
      const filter = context.createBiquadFilter();
      filter.type = 'bandpass';
      filter.Q.value = 0.5;
      const gain = context.createGain();
      gain.gain.value = 0;
      running.connect(filter).connect(gain).connect(master);
      running.start();
      stream = { gain, filter };
    },
    play(sound: Sound) {
      sounds[sound]();
    },
    /** Runs as loudly as the water does, from 0 to 1, with bubbles in it. */
    flow(amount: number) {
      if (!context || !stream) return;
      const now = context.currentTime;
      stream.gain.gain.cancelScheduledValues(now);
      stream.gain.gain.setTargetAtTime(amount * 0.075, now, 0.12);
      // Falls silent by itself when no frame follows
      stream.gain.gain.setTargetAtTime(0, now + 0.25, 0.12);
      stream.filter.frequency.cancelScheduledValues(now);
      stream.filter.frequency.setTargetAtTime(500 + amount * 900, now, 0.2);
      if (amount > 0.08 && now > bubble) {
        bubble = now + (0.05 + Math.random() * 0.16) / amount;
        const pitch = 420 + Math.random() * 900;
        tone([pitch, pitch * 1.7], 0.06, 0.035 * Math.min(amount * 2, 1));
      }
    },
    volume(value: number) {
      volume = value;
      if (context && master) master.gain.setTargetAtTime(value, context.currentTime, 0.05);
    },
    destroy() {
      void context?.close();
      context = undefined;
    },
  };
}
