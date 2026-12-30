/** Loudness of everything, and the most plips of falling drops a second. */
const LEVEL = 0.5;
const PLIPS = 16;
/** A pentatonic scale in Hz that drops and chimes fall on. */
const SCALE = [523.25, 587.33, 659.25, 783.99, 880, 1046.5, 1174.66, 1318.51];

export interface Sounds {
  /** How hard it rains and how fast land and water move, each from 0 to 1. */
  update(rain: number, rush: number, on: boolean): void;
  /** Starts sound. Browsers allow it from a press or a drag. */
  wake(): void;
  /** A rising chime for a rainbow. */
  chime(): void;
  /** A whistle that slides down after a lake, and the plops of two boats. */
  slide(): void;
  /** One hiccup of a face that cries. */
  sob(): void;
  /** A soft knock for a face that is chosen. */
  knock(): void;
  destroy(): void;
}

const pick = () => SCALE[Math.floor(Math.random() * SCALE.length)]!;

/** Rain, rushing water and drops, made as they sound. Silent where there is no `AudioContext`. */
export function createSounds(): Sounds {
  let context: AudioContext | undefined;
  let out: GainNode | undefined;
  let patter: GainNode | undefined;
  let flood: GainNode | undefined;
  let next = 0;

  const start = () => {
    if (context || typeof AudioContext === 'undefined') return;
    context = new AudioContext();
    const limiter = context.createDynamicsCompressor();
    limiter.threshold.value = -14;
    limiter.ratio.value = 12;
    out = context.createGain();
    out.gain.value = 0;
    out.connect(limiter).connect(context.destination);

    const { sampleRate } = context;
    const noise = context.createBuffer(1, sampleRate * 3, sampleRate);
    const samples = noise.getChannelData(0);
    for (let i = 0; i < samples.length; i++) samples[i] = Math.random() * 2 - 1;
    const band = (type: BiquadFilterType, frequency: number, q: number) => {
      const source = context!.createBufferSource();
      source.buffer = noise;
      source.loop = true;
      const filter = context!.createBiquadFilter();
      filter.type = type;
      filter.frequency.value = frequency;
      filter.Q.value = q;
      const gain = context!.createGain();
      gain.gain.value = 0;
      source.connect(filter).connect(gain).connect(out!);
      source.start(0, Math.random() * 2);
      return gain;
    };
    patter = band('bandpass', 4200, 0.4);
    flood = band('lowpass', 520, 0.8);
  };

  /** One note that slides from `from` to `to` Hz. */
  const note = (from: number, to: number, loud: number, length: number, after = 0) => {
    if (!context || !out) return;
    const at = context.currentTime + after;
    const tone = context.createOscillator();
    const gain = context.createGain();
    tone.frequency.setValueAtTime(from, at);
    tone.frequency.exponentialRampToValueAtTime(to, at + length);
    gain.gain.setValueAtTime(0, at);
    gain.gain.linearRampToValueAtTime(loud, at + 0.008);
    gain.gain.exponentialRampToValueAtTime(0.0001, at + length);
    tone.connect(gain).connect(out);
    tone.start(at);
    tone.stop(at + length + 0.02);
  };

  return {
    wake() {
      start();
      if (context?.state === 'suspended') void context.resume();
    },
    update(rain, rush, on) {
      if (!context || !out || !patter || !flood) return;
      const now = context.currentTime;
      out.gain.setTargetAtTime(on ? LEVEL : 0, now, 0.08);
      patter.gain.setTargetAtTime(rain * 0.1, now, 0.15);
      flood.gain.setTargetAtTime(rush * 0.5, now, 0.12);
      if (!on || rain < 0.05 || now < next) return;
      const pitch = pick() * 1.5;
      note(pitch * 0.8, pitch * 1.25, 0.05 * rain, 0.07);
      next = now + (0.4 + Math.random() * 1.2) / (PLIPS * rain);
    },
    chime() {
      for (const [k, step] of [0, 2, 3, 5, 7].entries()) {
        note(SCALE[step]!, SCALE[step]!, 0.09, 0.9, k * 0.09);
      }
    },
    slide() {
      note(1180, 260, 0.1, 0.95);
      for (const [k, pitch] of [300, 380].entries())
        note(pitch, pitch * 1.9, 0.2, 0.13, 1.1 + k * 0.16);
    },
    sob() {
      note(520, 760, 0.05, 0.09);
      note(700, 390, 0.06, 0.24, 0.1);
    },
    knock() {
      note(210, 120, 0.3, 0.14);
    },
    destroy() {
      void context?.close();
      context = undefined;
    },
  };
}
