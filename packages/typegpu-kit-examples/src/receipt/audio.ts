// The printer's sounds, made as they play. Silent until a press, and wherever there is no
// AudioContext

import type { Cue } from './director.ts';

/** Peak loudness of each cue. */
const LOUD = {
  pass: 0.05,
  open: 0.16,
  rip: 0.3,
  grab: 0.08,
  ding: 0.12,
  tick: 0.09,
  button: 0.16,
} satisfies Record<Cue, number>;

export type Audio = ReturnType<typeof createAudio>;

export function createAudio(on: () => boolean) {
  let context: AudioContext | undefined;
  let out: AudioNode | undefined;
  let noise: AudioBuffer | undefined;

  /** Opens the speakers. Browsers allow it only from a press or a drag. */
  const wake = () => {
    if (context || !on() || typeof AudioContext === 'undefined') return;
    context = new AudioContext();
    const limiter = context.createDynamicsCompressor();
    limiter.threshold.value = -14;
    limiter.ratio.value = 12;
    limiter.connect(context.destination);
    out = limiter;
    noise = context.createBuffer(1, context.sampleRate, context.sampleRate);
    const data = noise.getChannelData(0);
    for (let k = 0; k < data.length; k++) data[k] = Math.random() * 2 - 1;
  };

  /** A gain that rises softly to `loud` and dies away over `seconds`. */
  const envelope = (loud: number, seconds: number, attack = 0.004, after = 0) => {
    const at = context!.currentTime + after;
    const gain = context!.createGain();
    gain.gain.setValueAtTime(0, at);
    gain.gain.linearRampToValueAtTime(loud, at + attack);
    gain.gain.exponentialRampToValueAtTime(1e-4, at + seconds);
    gain.connect(out!);
    return { gain, at };
  };

  const hiss = (
    loud: number,
    seconds: number,
    from: number,
    to: number,
    options: { q?: number; attack?: number; after?: number; pan?: number } = {},
  ) => {
    const { q = 1, attack, after, pan = 0 } = options;
    const { gain, at } = envelope(loud, seconds, attack, after);
    const source = context!.createBufferSource();
    source.buffer = noise!;
    source.loop = true;
    const band = context!.createBiquadFilter();
    band.type = 'bandpass';
    band.Q.value = q;
    band.frequency.setValueAtTime(from, at);
    band.frequency.exponentialRampToValueAtTime(to, at + seconds);
    const panner = context!.createStereoPanner();
    panner.pan.value = pan;
    source.connect(band).connect(panner).connect(gain);
    source.start(at, Math.random() * 0.5);
    source.stop(at + seconds);
  };

  const tone = (
    type: OscillatorType,
    loud: number,
    seconds: number,
    from: number,
    to: number,
    after = 0,
  ) => {
    const { gain, at } = envelope(loud, seconds, 0.005, after);
    const source = context!.createOscillator();
    source.type = type;
    source.frequency.setValueAtTime(from, at);
    source.frequency.exponentialRampToValueAtTime(to, at + seconds);
    source.connect(gain);
    source.start(at);
    source.stop(at + seconds);
  };

  /** Plays a cue. `way` is the side a pass of the head runs to. */
  const play = (cue: Cue, way = 0) => {
    if (!context || !on() || context.state !== 'running') return;
    const loud = LOUD[cue];
    if (cue === 'pass') {
      // The head's needles, then the feed's click
      hiss(loud, 0.075, way > 0 ? 2300 : 2700, way > 0 ? 2900 : 2200, { q: 3, pan: way * 0.25 });
      tone('triangle', loud * 0.7, 0.05, way > 0 ? 196 : 220, 150);
    } else if (cue === 'open') {
      tone('sine', loud, 0.34, 150, 420);
      tone('triangle', loud * 0.35, 0.22, 620, 930, 0.07);
      hiss(loud * 0.35, 0.3, 500, 2600, { attack: 0.08 });
    } else if (cue === 'rip') {
      for (let k = 0; k < 9; k++) {
        hiss(loud * (0.5 + 0.5 * Math.random()), 0.06, 1800 + k * 330, 3600 + k * 260, {
          q: 0.8,
          after: k * 0.024,
        });
      }
      hiss(loud * 0.35, 0.5, 2600, 500, { attack: 0.03, after: 0.18 });
    } else if (cue === 'grab') {
      hiss(loud, 0.09, 3200, 1500, { q: 0.7 });
    } else if (cue === 'tick') {
      // Two short strokes for the tick, then the long one
      hiss(loud, 0.07, 2400, 3300, { q: 2, attack: 0.02 });
      hiss(loud, 0.09, 3000, 4200, { q: 2, attack: 0.02, after: 0.08 });
      hiss(loud, 0.24, 2600, 3900, { q: 2, attack: 0.05, after: 0.23, pan: 0.2 });
    } else if (cue === 'ding') {
      tone('sine', loud, 0.9, 1318, 1315);
      tone('sine', loud * 0.4, 0.6, 2637, 2630);
    } else {
      tone('triangle', loud, 0.09, 260, 120);
      hiss(loud * 0.5, 0.03, 3000, 1800);
    }
  };

  return {
    wake,
    play,
    destroy() {
      void context?.close();
      context = undefined;
    },
  };
}
