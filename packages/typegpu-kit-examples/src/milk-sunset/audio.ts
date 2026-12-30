// The bar's sounds, made on the spot: a drop, a spoon against the glass, an olive. Silent where
// there is no `AudioContext`

import type { Sound } from './show.ts';

/** Ratios of a tumbler's ringing modes to its lowest. */
const MODES = [1, 2.32, 4.25, 6.63];

export function createAudio() {
  let context: AudioContext | undefined;
  let out: AudioNode | undefined;
  let on = true;

  /** Starts the audio at the first touch, as browsers ask. */
  const wake = () => {
    if (!on || typeof AudioContext === 'undefined') {
      return;
    }
    if (context) {
      // Browsers and phones suspend a context they started, as when the page is hidden
      if (context.state === 'suspended') {
        void context.resume();
      }
      return;
    }
    context = new AudioContext();
    const limiter = context.createDynamicsCompressor();
    limiter.threshold.value = -14;
    limiter.ratio.value = 12;
    const volume = context.createGain();
    volume.gain.value = 0.5;
    limiter.connect(volume).connect(context.destination);
    out = limiter;
  };

  const tone = (from: number, to: number, loud: number, lasts: number, after = 0) => {
    if (!context || !out) {
      return;
    }
    const start = context.currentTime + after;
    const oscillator = context.createOscillator();
    const gain = context.createGain();
    oscillator.frequency.setValueAtTime(from, start);
    oscillator.frequency.exponentialRampToValueAtTime(to, start + lasts * 0.4);
    gain.gain.setValueAtTime(0, start);
    gain.gain.linearRampToValueAtTime(loud, start + 0.004);
    gain.gain.exponentialRampToValueAtTime(1e-4, start + lasts);
    oscillator.connect(gain).connect(out);
    oscillator.start(start);
    oscillator.stop(start + lasts + 0.02);
  };

  const clink = (pitch: number, loud: number, after = 0) =>
    MODES.forEach((mode, i) =>
      tone(pitch * mode, pitch * mode, loud / (1 + i * 1.6), 1.1 / (1 + i), after),
    );

  return {
    wake,
    play(sound: Sound) {
      if (!on) {
        return;
      }
      if (sound === 'drop') {
        tone(420, 1250, 0.32, 0.16);
        tone(760, 1900, 0.12, 0.1, 0.07);
      } else if (sound === 'stir') {
        for (let i = 0; i < 5; i++) {
          clink(1480 + (i % 2) * 90, 0.09 - i * 0.012, 0.05 + i * 0.33);
        }
      } else if (sound === 'olive') {
        tone(190, 460, 0.34, 0.2);
        clink(1620, 0.05, 0.05);
      } else {
        clink(1240, 0.08);
      }
    },
    set(sound: boolean) {
      on = sound;
    },
    destroy() {
      void context?.close();
      context = undefined;
      out = undefined;
    },
  };
}
