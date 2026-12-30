/** Loudness of everything. */
const LEVEL = 0.4;

/** The lamp's sounds, made as they play. Silent where there is no `AudioContext`. */
export function createSounds() {
  let context: AudioContext | undefined;
  let out: GainNode | undefined;
  let on = true;

  /** One soft note that slides from `from` to `to` Hz. */
  const note = (from: number, to: number, loud: number, length: number, after: number) => {
    if (!context || !out) return;
    const at = context.currentTime + after;
    const tone = context.createOscillator();
    const gain = context.createGain();
    tone.type = 'triangle';
    tone.frequency.setValueAtTime(from, at);
    tone.frequency.exponentialRampToValueAtTime(to, at + length);
    gain.gain.setValueAtTime(0, at);
    gain.gain.linearRampToValueAtTime(loud, at + 0.004);
    gain.gain.exponentialRampToValueAtTime(0.0001, at + length);
    tone.connect(gain).connect(out);
    tone.start(at);
    tone.stop(at + length + 0.02);
  };

  return {
    /** Starts sound. Browsers allow it from a press or a drag. */
    wake() {
      if (typeof AudioContext === 'undefined') return;
      if (!context) {
        context = new AudioContext();
        const limiter = context.createDynamicsCompressor();
        limiter.threshold.value = -14;
        limiter.ratio.value = 12;
        out = context.createGain();
        out.gain.value = on ? LEVEL : 0;
        out.connect(limiter).connect(context.destination);
      }
      if (context.state === 'suspended') void context.resume();
    },
    level(next: boolean) {
      on = next;
      if (context && out) out.gain.setTargetAtTime(on ? LEVEL : 0, context.currentTime, 0.05);
    },
    /** A tap on glass, and the crackle of a loose bulb as the lamp stutters. */
    click() {
      note(1480, 1460, 0.22, 0.5, 0);
      note(2960, 2900, 0.07, 0.3, 0);
      for (const after of [0.05, 0.16, 0.21, 0.31, 0.36, 0.42]) note(190, 70, 0.16, 0.035, after);
    },
    destroy() {
      void context?.close();
      context = undefined;
    },
  };
}
