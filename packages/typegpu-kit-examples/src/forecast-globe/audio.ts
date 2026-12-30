/** Loudest the whole thing gets. */
const LOUD = 0.5;
/** Partials of a struck glass ball, as ratios to its lowest, with their share and seconds to fade. */
const GLASS = [
  [1, 1, 0.9],
  [2.32, 0.55, 0.6],
  [4.25, 0.32, 0.34],
  [6.63, 0.16, 0.2],
] as const;

/** What a frame sounds like. */
export interface Scene {
  /** How stirred the liquid is, how hard it rains, and how much it storms, from 0 to 1. */
  readonly whirl: number;
  readonly rain: number;
  readonly storm: number;
}

/**
 * Clinks, slosh and a storm heard through glass, all synthesised. It stays silent, and makes no
 * context, until `wake`, which a press calls, and for good where there is no Web Audio.
 */
export function createAudio() {
  let context: AudioContext | undefined;
  let out: GainNode;
  let weather: GainNode;
  let slosh: GainNode;
  let sloshTone: BiquadFilterNode;
  let noise: AudioBuffer;
  let on = true;
  let frames = 0;

  /** Loops the noise through a filter into a gain that starts silent. */
  const bed = (audio: AudioContext, type: BiquadFilterType, frequency: number, q: number) => {
    const source = new AudioBufferSourceNode(audio, { buffer: noise, loop: true });
    const filter = new BiquadFilterNode(audio, { type, frequency, Q: q });
    const gain = new GainNode(audio, { gain: 0 });
    source.connect(filter).connect(gain).connect(out);
    source.start();
    return { filter, gain };
  };

  const start = () => {
    const audio = new AudioContext();
    context = audio;
    const limiter = new DynamicsCompressorNode(audio, {
      threshold: -14,
      ratio: 12,
      attack: 0.003,
      release: 0.2,
    });
    out = new GainNode(audio, { gain: on ? LOUD : 0 });
    out.connect(limiter).connect(audio.destination);
    noise = new AudioBuffer({ length: audio.sampleRate * 2, sampleRate: audio.sampleRate });
    const samples = noise.getChannelData(0);
    for (let i = 0; i < samples.length; i++) samples[i] = Math.random() * 2 - 1;
    weather = bed(audio, 'lowpass', 520, 0.4).gain;
    const stir = bed(audio, 'bandpass', 420, 1.1);
    slosh = stir.gain;
    sloshTone = stir.filter;
  };

  /** A short burst of the noise. */
  const burst = (
    type: BiquadFilterType,
    frequency: number,
    loud: number,
    seconds: number,
    attack = 0.004,
  ) => {
    if (!context) return;
    const now = context.currentTime;
    const source = new AudioBufferSourceNode(context, { buffer: noise, loop: true });
    const filter = new BiquadFilterNode(context, { type, frequency, Q: 0.7 });
    const gain = new GainNode(context, { gain: 0 });
    gain.gain.setValueAtTime(0, now);
    gain.gain.linearRampToValueAtTime(loud, now + attack);
    gain.gain.exponentialRampToValueAtTime(0.0008, now + seconds);
    source.connect(filter).connect(gain).connect(out);
    source.start(now, Math.random());
    source.stop(now + seconds);
  };

  return {
    /** Starts the sound; call it from a press or a drag, as browsers ask. */
    wake() {
      if (typeof AudioContext === 'undefined' || !on) return;
      if (!context) start();
      else if (context.state === 'suspended') void context.resume();
    },
    mute(muted: boolean) {
      on = !muted;
      if (context) out.gain.setTargetAtTime(on ? LOUD : 0, context.currentTime, 0.03);
    },
    /** A knock on the glass, `hard` from 0 to 1. */
    clink(hard: number) {
      if (!context) return;
      const now = context.currentTime;
      const low = 1180 * (0.94 + Math.random() * 0.12);
      for (const [ratio, share, seconds] of GLASS) {
        const tone = new OscillatorNode(context, { frequency: low * ratio });
        const gain = new GainNode(context, { gain: 0 });
        gain.gain.setValueAtTime(0, now);
        gain.gain.linearRampToValueAtTime(0.22 * share * hard, now + 0.003);
        gain.gain.exponentialRampToValueAtTime(0.0005, now + seconds);
        tone.connect(gain).connect(out);
        tone.start(now);
        tone.stop(now + seconds);
      }
    },
    /** The plinth on the table. */
    thud(hard: number) {
      burst('lowpass', 190, 1.5 * hard, 0.16);
      burst('bandpass', 1500, 0.12 * hard, 0.05);
    },
    thunder() {
      burst('lowpass', 130, 2.2, 2.4, 0.05);
      burst('lowpass', 420, 0.35, 0.7, 0.01);
    },
    /** Follows the weather; call it every frame, and every sixth counts. */
    follow(scene: Scene) {
      if (!context || ++frames % 6) return;
      const now = context.currentTime;
      weather.gain.setTargetAtTime(scene.rain * 0.1 + scene.storm * 0.08, now, 0.25);
      slosh.gain.setTargetAtTime(Math.min(scene.whirl, 1) ** 2 * 0.3, now, 0.06);
      sloshTone.frequency.setTargetAtTime(260 + scene.whirl * 520, now, 0.08);
    },
    destroy() {
      void context?.close();
      context = undefined;
    },
  };
}
