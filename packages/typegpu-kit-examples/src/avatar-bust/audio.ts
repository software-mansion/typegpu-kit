// Sounds made as they play: stone taps, a sneeze, a huff and the click of glasses landing

import type { Reaction } from './mood.ts';

/** Loudness of everything together. */
const VOLUME = 0.32;

/**
 * The wall's sounds. Silent until `wake`, which a press calls, since browsers start audio only for
 * one, and where there is no `AudioContext`.
 */
export function createAudio() {
  let context: AudioContext | undefined;
  let out: GainNode | undefined;
  let hiss: AudioBuffer | undefined;
  let on = true;

  const wake = () => {
    if (context || typeof AudioContext === 'undefined') return;
    context = new AudioContext();
    const limiter = context.createDynamicsCompressor();
    limiter.threshold.value = -12;
    limiter.ratio.value = 12;
    out = context.createGain();
    out.gain.value = on ? VOLUME : 0;
    out.connect(limiter).connect(context.destination);
    hiss = context.createBuffer(1, context.sampleRate, context.sampleRate);
    const samples = hiss.getChannelData(0);
    for (let i = 0; i < samples.length; i++) samples[i] = Math.random() * 2 - 1;
  };

  /** A loudness that swells to `peak` over `attack` seconds and dies away over `fall`. */
  const swell = (at: number, peak: number, attack: number, fall: number) => {
    const gain = context!.createGain();
    gain.gain.setValueAtTime(0.0001, at);
    gain.gain.exponentialRampToValueAtTime(peak, at + attack);
    gain.gain.exponentialRampToValueAtTime(0.0001, at + attack + fall);
    gain.connect(out!);
    return gain;
  };

  const tone = (from: number, to: number, peak: number, fall: number, delay = 0) => {
    if (!context || !on) return;
    const at = context.currentTime + delay;
    const voice = context.createOscillator();
    voice.type = 'triangle';
    voice.frequency.setValueAtTime(from, at);
    voice.frequency.exponentialRampToValueAtTime(to, at + fall);
    voice.connect(swell(at, peak, 0.006, fall));
    voice.start(at);
    voice.stop(at + fall + 0.1);
  };

  const breath = (
    from: number,
    to: number,
    peak: number,
    attack: number,
    fall: number,
    delay = 0,
  ) => {
    if (!context || !on || !hiss) return;
    const at = context.currentTime + delay;
    const noise = context.createBufferSource();
    noise.buffer = hiss;
    const band = context.createBiquadFilter();
    band.type = 'bandpass';
    band.Q.value = 1.4;
    band.frequency.setValueAtTime(from, at);
    band.frequency.exponentialRampToValueAtTime(to, at + attack + fall);
    noise.connect(band).connect(swell(at, peak, attack, fall));
    noise.start(at, 0, attack + fall + 0.1);
  };

  return {
    wake,

    /** Plays sounds, or none. */
    set on(value: boolean) {
      on = value;
      if (out) out.gain.value = on ? VOLUME : 0;
    },

    /** A knuckle on marble, then what the member makes of it. */
    tap(reaction: Reaction) {
      tone(520, 300, 0.5, 0.07);
      tone(1370, 1180, 0.16, 0.05);
      if (reaction === 'sulk') breath(900, 260, 0.35, 0.05, 0.45, 0.25);
      if (reaction === 'sneeze') breath(500, 1500, 0.2, 0.5, 0.12, 0.15);
    },
    sneeze() {
      breath(3200, 700, 1, 0.008, 0.38);
      tone(330, 110, 0.35, 0.16);
    },
    land() {
      tone(1900, 1500, 0.3, 0.04);
      tone(2500, 2300, 0.14, 0.09, 0.05);
    },

    destroy() {
      void context?.close();
      context = undefined;
    },
  };
}
