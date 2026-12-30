// The plop of food on water, and a small nibble, made with Web Audio on the first touch

/** Silent where there is no Web Audio, such as in Node and React Native. */
export function createSound() {
  let context: AudioContext | undefined;
  let out: AudioNode | undefined;

  const open = () => {
    if (typeof AudioContext === 'undefined') return undefined;
    if (!context) {
      context = new AudioContext();
      const limit = new DynamicsCompressorNode(context, { threshold: -14, ratio: 12 });
      limit.connect(context.destination);
      out = limit;
    }
    void context.resume();
    return context;
  };

  /** A sine that bends from one pitch to another as it fades. */
  const drip = (from: number, to: number, seconds: number, level: number, wait = 0) => {
    if (!context || !out) return;
    const start = context.currentTime + wait;
    const tone = new OscillatorNode(context, { frequency: from });
    const gain = new GainNode(context, { gain: 0 });
    tone.frequency.setValueAtTime(from, start);
    tone.frequency.exponentialRampToValueAtTime(to, start + seconds * 0.6);
    gain.gain.setValueAtTime(0, start);
    gain.gain.linearRampToValueAtTime(level, start + 0.006);
    gain.gain.exponentialRampToValueAtTime(0.0001, start + seconds);
    tone.connect(gain).connect(out);
    tone.start(start);
    tone.stop(start + seconds);
  };

  return {
    /** Call from a press, which lets the page make sound. */
    plop() {
      if (!open()) return;
      drip(260, 900, 0.16, 0.25);
      drip(420, 1300, 0.1, 0.1, 0.07);
    },
    nibble() {
      drip(700, 1100, 0.05, 0.05);
      drip(620, 1000, 0.05, 0.04, 0.08);
    },
    destroy() {
      void context?.close();
      context = undefined;
    },
  };
}
