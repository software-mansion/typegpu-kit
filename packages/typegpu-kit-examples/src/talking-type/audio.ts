const VOLUME = 0.42;
/** A calm scale, in hertz. */
const NOTES = [392, 440, 523.25, 587.33, 659.25, 783.99];

/** The page's sounds, silent until `wake`, and where there is no Web Audio. */
export function createSound() {
  let context: AudioContext | undefined;
  let out: GainNode | undefined;
  let paper: AudioBuffer | undefined;

  /** A struck wooden bar: a sine and a short partial two octaves up. */
  const bar = (pitch: number, loudness: number, after = 0) => {
    if (!context || !out || context.state !== 'running') return;
    const start = context.currentTime + after;
    for (const [ratio, share, long] of [
      [1, 1, 0.5],
      [3.98, 0.22, 0.12],
    ] as const) {
      const tone = context.createOscillator();
      tone.frequency.value = pitch * ratio;
      const gain = context.createGain();
      gain.gain.setValueAtTime(0, start);
      gain.gain.linearRampToValueAtTime(loudness * share, start + 0.005);
      gain.gain.exponentialRampToValueAtTime(0.0001, start + long);
      tone.connect(gain).connect(out);
      tone.start(start);
      tone.stop(start + long + 0.02);
    }
  };
  /** Paper moving: noise through a band that slides from one pitch to another. */
  const rustle = (from: number, to: number, long: number, loudness: number) => {
    if (!context || !out || !paper || context.state !== 'running') return;
    const start = context.currentTime;
    const noise = context.createBufferSource();
    noise.buffer = paper;
    noise.loop = true;
    const band = context.createBiquadFilter();
    band.type = 'bandpass';
    band.Q.value = 0.8;
    band.frequency.setValueAtTime(from, start);
    band.frequency.exponentialRampToValueAtTime(to, start + long);
    const gain = context.createGain();
    gain.gain.setValueAtTime(0, start);
    gain.gain.linearRampToValueAtTime(loudness, start + long * 0.25);
    gain.gain.exponentialRampToValueAtTime(0.0001, start + long);
    noise.connect(band).connect(gain).connect(out);
    noise.start(start);
    noise.stop(start + long + 0.02);
  };
  const note = () => NOTES[Math.floor(Math.random() * NOTES.length)]!;

  return {
    /** Starts the sound, from a press or a drag. */
    wake() {
      if (typeof AudioContext === 'undefined') return;
      if (!context) {
        context = new AudioContext();
        const limiter = context.createDynamicsCompressor();
        limiter.threshold.value = -16;
        limiter.ratio.value = 12;
        limiter.attack.value = 0.003;
        out = context.createGain();
        out.gain.value = VOLUME;
        out.connect(limiter).connect(context.destination);
        paper = context.createBuffer(1, context.sampleRate, context.sampleRate);
        const samples = paper.getChannelData(0);
        for (let i = 0; i < samples.length; i++) samples[i] = Math.random() * 2 - 1;
      }
      if (context.state === 'suspended') void context.resume();
    },
    tick: () => bar(1174.66, 0.1),
    /** The text lets go of its lines. */
    release() {
      rustle(500, 2400, 0.9, 0.16);
      NOTES.forEach((pitch, i) => bar(pitch, 0.09, i * 0.07));
    },
    scatter() {
      rustle(2600, 700, 0.6, 0.24);
      bar(note(), 0.12);
    },
    bump: () => bar(note() / 2, 0.16),
    destroy() {
      void context?.close();
      context = undefined;
    },
  };
}
