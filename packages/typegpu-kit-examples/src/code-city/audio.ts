// The editor's sounds, made as they are needed: the city lifting off, a landing, a key, and a tread

import type { Sound } from './play.ts';

export function createSounds(on: () => boolean) {
  let context: AudioContext | undefined;
  let out: AudioNode | undefined;
  let noise: AudioBuffer | undefined;

  const open = () => {
    if (context || typeof AudioContext === 'undefined') return;
    context = new AudioContext();
    const limiter = context.createDynamicsCompressor();
    limiter.threshold.value = -14;
    limiter.ratio.value = 14;
    const level = context.createGain();
    level.gain.value = 0.55;
    level.connect(limiter).connect(context.destination);
    out = level;
    noise = context.createBuffer(1, context.sampleRate * 2, context.sampleRate);
    const samples = noise.getChannelData(0);
    for (let i = 0; i < samples.length; i++) samples[i] = Math.random() * 2 - 1;
  };

  /** A note that slides from one pitch to another and dies away. */
  const note = (
    type: OscillatorType,
    [from, to]: readonly [number, number],
    { at = 0, attack = 0.01, length = 0.3, level = 0.2 },
  ) => {
    if (!context || !out) return;
    const start = context.currentTime + at;
    const tone = context.createOscillator();
    const loud = context.createGain();
    tone.type = type;
    tone.frequency.setValueAtTime(from, start);
    tone.frequency.exponentialRampToValueAtTime(to, start + length);
    loud.gain.setValueAtTime(0, start);
    loud.gain.linearRampToValueAtTime(level, start + attack);
    loud.gain.exponentialRampToValueAtTime(0.0001, start + length);
    tone.connect(loud).connect(out);
    tone.start(start);
    tone.stop(start + length + 0.02);
  };

  /** Air through a band that slides from one pitch to another. */
  const air = (
    [from, to]: readonly [number, number],
    { at = 0, attack = 0.01, length = 0.3, level = 0.2, sharp = 1 },
  ) => {
    if (!context || !out || !noise) return;
    const start = context.currentTime + at;
    const breath = context.createBufferSource();
    const band = context.createBiquadFilter();
    const loud = context.createGain();
    breath.buffer = noise;
    breath.loop = true;
    band.type = 'bandpass';
    band.Q.value = sharp;
    band.frequency.setValueAtTime(from, start);
    band.frequency.exponentialRampToValueAtTime(to, start + length);
    loud.gain.setValueAtTime(0, start);
    loud.gain.linearRampToValueAtTime(level, start + attack);
    loud.gain.exponentialRampToValueAtTime(0.0001, start + length);
    breath.connect(band).connect(loud).connect(out);
    breath.start(start, Math.random());
    breath.stop(start + length + 0.02);
  };

  const key = (at: number, level = 0.16) => {
    air([2600, 1900], { at, attack: 0.002, length: 0.05, level, sharp: 2 });
    note('sine', [190, 120], { at, attack: 0.002, length: 0.06, level: level * 0.9 });
  };

  const sounds: Readonly<Record<Sound, () => void>> = {
    lift() {
      air([180, 900], { attack: 1.1, length: 2.8, level: 0.16 });
      // Towers clicking up into place, quicker and then slower, over a rising fifth
      for (let i = 0; i < 16; i++) key(0.08 + (i / 16) ** 0.8 * 1.5, 0.03 + 0.05 * Math.random());
      for (const [i, pitch] of [146.8, 220, 293.7, 440].entries())
        note('triangle', [pitch * 0.98, pitch], {
          at: 0.2 + i * 0.22,
          attack: 0.35,
          length: 2.4,
          level: 0.05,
        });
    },
    squash() {
      note('sine', [120, 34], { attack: 0.004, length: 0.5, level: 0.75 });
      air([900, 180], { attack: 0.003, length: 0.24, level: 0.5, sharp: 0.7 });
      for (let i = 0; i < 9; i++) key(0.12 + i * 0.07 + Math.random() * 0.03, 0.07);
    },
    land() {
      key(0, 0.2);
      for (const [i, pitch] of [587.3, 880].entries())
        note('sine', [pitch, pitch], { at: 0.05 + i * 0.1, length: 0.9, level: 0.12 });
    },
    right() {
      for (const [i, pitch] of [440, 587.3, 880].entries())
        note('triangle', [pitch, pitch], { at: i * 0.07, length: 0.5, level: 0.1 });
    },
    type() {
      for (let i = 0; i < 4; i++) key(i * 0.09);
    },
  };

  return {
    /** Lets sound start, from a gesture. Does nothing where there is no Web Audio. */
    wake() {
      if (!on()) return;
      open();
      if (context?.state === 'suspended') void context.resume();
    },
    play(name: Sound) {
      if (on() && context && context.state !== 'closed') sounds[name]();
    },
    destroy() {
      void context?.close();
      context = undefined;
    },
  };
}
