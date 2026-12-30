// Stones knocking together, and the sun dropping into its ring, made with the Web Audio API

/** The seconds from the first knock to the last of one flurry that still sound apart. */
const APART = 0.012;
const VOLUME = 0.32;

/** Partials of a struck pebble: pitch against its lowest, loudness, and seconds to fade. */
const PEBBLE = [
  [1, 1, 0.05],
  [2.31, 0.5, 0.032],
  [3.87, 0.28, 0.02],
] as const;

/**
 * Makes the sounds. Nothing starts until `wake`, which a press must call, and nothing sounds where
 * there is no `AudioContext`, as in tests and React Native.
 */
export function createAudio() {
  let context: AudioContext | undefined;
  let out: AudioNode | undefined;
  let last = 0;

  const wake = () => {
    if (context?.state === 'suspended') void context.resume();
    if (context || typeof AudioContext === 'undefined') return;
    context = new AudioContext();
    const limiter = context.createDynamicsCompressor();
    limiter.threshold.value = -14;
    limiter.ratio.value = 12;
    limiter.attack.value = 0.002;
    const gain = context.createGain();
    gain.gain.value = VOLUME;
    gain.connect(limiter).connect(context.destination);
    out = gain;
  };

  const strike = (
    pitch: number,
    loud: number,
    pan: number,
    partials: readonly (readonly [number, number, number])[],
  ) => {
    if (!context || !out || context.state !== 'running') return;
    const at = Math.max(context.currentTime + 0.002, last + APART);
    if (at > context.currentTime + 0.25) return;
    last = at;
    const panner = context.createStereoPanner();
    panner.pan.value = Math.min(Math.max(pan, -1), 1) * 0.7;
    panner.connect(out);
    const longest = Math.max(...partials.map(([, , fade]) => fade));
    setTimeout(() => panner.disconnect(), (at - context.currentTime + longest * 2.4) * 1000 + 100);
    for (const [ratio, level, fade] of partials) {
      const tone = context.createOscillator();
      const gain = context.createGain();
      tone.frequency.setValueAtTime(pitch * ratio * 1.06, at);
      tone.frequency.exponentialRampToValueAtTime(pitch * ratio, at + 0.012);
      gain.gain.setValueAtTime(0, at);
      gain.gain.linearRampToValueAtTime(level * loud, at + 0.0015);
      gain.gain.exponentialRampToValueAtTime(0.0004, at + fade * 2.4);
      tone.connect(gain).connect(panner);
      tone.start(at);
      tone.stop(at + fade * 2.4 + 0.02);
    }
  };

  return {
    wake,
    /** Knocks a stone, `size` from 0 to 1 and `pan` from -1 at the left to 1. */
    clack(size: number, pan: number) {
      strike(1500 - 700 * size + 260 * Math.random(), 0.35 + 0.35 * size, pan, PEBBLE);
    },
    /** The sun drops into its ring. */
    tock() {
      strike(392, 0.7, -0.4, [
        [1, 1, 0.09],
        [1.5, 0.45, 0.22],
        [2.76, 0.3, 0.05],
      ]);
    },
    destroy() {
      void context?.close();
      context = undefined;
    },
  };
}
