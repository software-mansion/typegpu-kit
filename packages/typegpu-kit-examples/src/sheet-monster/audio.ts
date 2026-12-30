const VOLUME = 0.4;

/** The sounds of an office with a cat in it, silent until `wake` and where there is no Web Audio. */
export function createSound() {
  let context: AudioContext | undefined;
  let out: GainNode | undefined;
  let hiss: AudioBuffer | undefined;
  let hushed = false;

  /** A burst of noise through a band around `pitch`. */
  const noise = (pitch: number, long: number, loud: number, later = 0, narrow = 1.2) => {
    if (hushed || !context || !out || !hiss || context.state !== 'running') return;
    const at = context.currentTime + later;
    const source = context.createBufferSource();
    source.buffer = hiss;
    const band = context.createBiquadFilter();
    band.type = 'bandpass';
    band.frequency.value = pitch;
    band.Q.value = narrow;
    const gain = context.createGain();
    gain.gain.setValueAtTime(0, at);
    gain.gain.linearRampToValueAtTime(loud, at + Math.min(0.012, long * 0.2));
    gain.gain.exponentialRampToValueAtTime(0.001, at + long);
    source.connect(band).connect(gain).connect(out);
    source.start(at, Math.random() * 0.5, long + 0.05);
  };
  const tone = (from: number, to: number, long: number, loud: number, later = 0) => {
    if (hushed || !context || !out || context.state !== 'running') return;
    const at = context.currentTime + later;
    const voice = context.createOscillator();
    voice.type = 'triangle';
    voice.frequency.setValueAtTime(from, at);
    voice.frequency.exponentialRampToValueAtTime(to, at + long);
    const gain = context.createGain();
    gain.gain.setValueAtTime(0, at);
    gain.gain.linearRampToValueAtTime(loud, at + 0.006);
    gain.gain.exponentialRampToValueAtTime(0.001, at + long);
    voice.connect(gain).connect(out);
    voice.start(at);
    voice.stop(at + long + 0.02);
  };

  return {
    /** Starts the sound, from a press or a drag. */
    wake() {
      if (typeof AudioContext === 'undefined') return;
      if (!context) {
        context = new AudioContext();
        const limiter = context.createDynamicsCompressor();
        limiter.threshold.value = -16;
        limiter.ratio.value = 12;
        limiter.attack.value = 0.002;
        out = context.createGain();
        out.gain.value = VOLUME;
        out.connect(limiter).connect(context.destination);
        hiss = context.createBuffer(1, context.sampleRate, context.sampleRate);
        const samples = hiss.getChannelData(0);
        for (let i = 0; i < samples.length; i++) samples[i] = Math.random() * 2 - 1;
      }
      if (context.state === 'suspended') void context.resume();
    },
    /** Whether it keeps quiet, as it does while nobody plays. */
    hush(quiet: boolean) {
      hushed = quiet;
    },
    /** A key pressed, as a figure is typed. */
    key() {
      noise(2600, 0.035, 0.5);
      noise(900, 0.05, 0.35, 0.012);
    },
    /** A paw put down on paper. */
    step: () => noise(420, 0.06, 0.16, 0, 0.8),
    leap: () => noise(700, 0.28, 0.2, 0, 0.6),
    /** Teeth through a figure, then three chews. */
    bite() {
      noise(1500, 0.07, 0.9);
      tone(190, 70, 0.12, 0.5);
      for (const k of [1, 2, 3]) noise(1100 + k * 160, 0.05, 0.4, 0.17 * k + 0.1);
    },
    /** A purr of `long` seconds: breaths of low noise, 24 beats a second. */
    purr(long: number) {
      for (let t = 0; t < long; t += 1 / 24) {
        const breath = 0.5 + 0.5 * Math.sin(t * 5);
        noise(110, 0.036, 0.35 * (0.3 + breath), t + 0.05, 1.6);
      }
    },
    /** Bars that shut, or rattle. */
    bars(loud: number) {
      for (const pitch of [523, 1387, 2219]) tone(pitch, pitch * 0.995, 0.35, 0.12 * loud);
      noise(3200, 0.05, 0.3 * loud);
    },
    /** Figures going back where they were. */
    undo() {
      for (const [k, pitch] of [392, 494, 587, 784].entries()) {
        tone(pitch, pitch, 0.12, 0.2, k * 0.07);
      }
    },
    destroy() {
      void context?.close();
      context = undefined;
    },
  };
}
