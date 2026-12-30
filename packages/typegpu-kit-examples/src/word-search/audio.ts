// The sounds of paper and pen, made as they are heard. Nothing sounds before a visitor's first press

const LOUD = 0.5;

export type Sound =
  | 'swell'
  | 'breach'
  | 'splash'
  | 'pop'
  | 'purr'
  | 'rumble'
  | 'tick'
  | 'pen'
  | 'strike'
  | 'home';

/** Noise through a filter that slides, rising and dying away. */
interface Hiss {
  readonly type: BiquadFilterType;
  readonly from: number;
  readonly to: number;
  readonly q?: number;
  readonly rise: number;
  readonly fall: number;
  readonly level: number;
  readonly after?: number;
}

/** A tone that slides. */
interface Note {
  readonly type?: OscillatorType;
  readonly from: number;
  readonly to: number;
  readonly rise: number;
  readonly fall: number;
  readonly level: number;
  readonly after?: number;
}

const HISSES: Readonly<Partial<Record<Sound, readonly Hiss[]>>> = {
  // Paper that strains, then a sheet shaken once
  swell: [{ type: 'bandpass', from: 240, to: 900, q: 1.1, rise: 0.3, fall: 0.25, level: 0.32 }],
  breach: [
    { type: 'bandpass', from: 700, to: 2600, q: 0.6, rise: 0.09, fall: 0.8, level: 0.42 },
    { type: 'lowpass', from: 500, to: 90, rise: 0.02, fall: 0.5, level: 0.5 },
  ],
  splash: [
    { type: 'bandpass', from: 2400, to: 380, q: 0.5, rise: 0.02, fall: 0.9, level: 0.5 },
    { type: 'highpass', from: 3800, to: 5200, rise: 0.12, fall: 0.7, level: 0.1, after: 0.06 },
  ],
  pop: [{ type: 'bandpass', from: 900, to: 300, q: 0.8, rise: 0.006, fall: 0.16, level: 0.5 }],
  rumble: [{ type: 'lowpass', from: 60, to: 170, q: 0.8, rise: 1.1, fall: 1.7, level: 0.9 }],
  // A felt tip on newsprint
  pen: [
    { type: 'bandpass', from: 2300, to: 3500, q: 2.2, rise: 0.08, fall: 0.34, level: 0.15 },
    {
      type: 'bandpass',
      from: 3300,
      to: 2300,
      q: 2.2,
      rise: 0.12,
      fall: 0.3,
      level: 0.13,
      after: 0.36,
    },
  ],
  strike: [{ type: 'bandpass', from: 2100, to: 4000, q: 1.8, rise: 0.03, fall: 0.22, level: 0.24 }],
  // The letters settle like rain on a tent
  home: [{ type: 'highpass', from: 2600, to: 4200, rise: 0.25, fall: 0.6, level: 0.07 }],
};

const NOTES: Readonly<Partial<Record<Sound, readonly Note[]>>> = {
  breach: [{ from: 58, to: 120, rise: 0.05, fall: 0.5, level: 0.4 }],
  splash: [{ from: 130, to: 46, rise: 0.008, fall: 0.45, level: 0.5 }],
  pop: [{ from: 190, to: 420, rise: 0.006, fall: 0.11, level: 0.28 }],
  tick: [{ type: 'triangle', from: 950, to: 520, rise: 0.003, fall: 0.045, level: 0.09 }],
};

/** A gain that rises to `level` and dies away, ready to be played into. */
const swelling = (
  audio: AudioContext,
  into: AudioNode,
  at: number,
  { rise, fall, level }: Pick<Hiss, 'rise' | 'fall' | 'level'>,
) => {
  const gain = audio.createGain();
  gain.gain.setValueAtTime(0, at);
  gain.gain.linearRampToValueAtTime(level, at + rise);
  gain.gain.setTargetAtTime(0, at + rise, fall / 3);
  gain.connect(into);
  return gain;
};

const note = (audio: AudioContext, into: AudioNode, sound: Note, detune = 1) => {
  const at = audio.currentTime + (sound.after ?? 0);
  const end = at + sound.rise + sound.fall * 2;
  const tone = audio.createOscillator();
  tone.type = sound.type ?? 'sine';
  tone.frequency.setValueAtTime(sound.from * detune, at);
  tone.frequency.exponentialRampToValueAtTime(sound.to * detune, end);
  tone.connect(swelling(audio, into, at, sound));
  tone.start(at);
  tone.stop(end);
};

export function createAudio() {
  let context: AudioContext | undefined;
  let out: GainNode | undefined;
  let noise: AudioBuffer | undefined;
  let on = true;

  const start = (audio: AudioContext) => {
    const limiter = audio.createDynamicsCompressor();
    limiter.threshold.value = -14;
    limiter.ratio.value = 12;
    limiter.attack.value = 0.003;
    limiter.connect(audio.destination);
    out = audio.createGain();
    out.gain.value = on ? LOUD : 0;
    out.connect(limiter);
    noise = audio.createBuffer(1, audio.sampleRate * 2, audio.sampleRate);
    const samples = noise.getChannelData(0);
    for (let i = 0; i < samples.length; i++) samples[i] = Math.random() * 2 - 1;
  };

  const hiss = (audio: AudioContext, into: AudioNode, sound: Hiss) => {
    const at = audio.currentTime + (sound.after ?? 0);
    const end = at + sound.rise + sound.fall * 2;
    const source = audio.createBufferSource();
    source.buffer = noise!;
    source.loop = true;
    const filter = audio.createBiquadFilter();
    filter.type = sound.type;
    filter.Q.value = sound.q ?? 0.7;
    filter.frequency.setValueAtTime(sound.from, at);
    filter.frequency.exponentialRampToValueAtTime(sound.to, end);
    source.connect(filter).connect(swelling(audio, into, at, sound));
    source.start(at, Math.random());
    source.stop(end);
  };

  /** Noise let through some two dozen times a second, in on one breath and out on the next. */
  const purr = (audio: AudioContext, into: AudioNode) => {
    for (const [after, rate] of [
      [0, 25],
      [1.1, 22],
    ] as const) {
      const at = audio.currentTime + after;
      const flutter = audio.createGain();
      flutter.gain.value = 0.5;
      const beat = audio.createOscillator();
      beat.frequency.value = rate;
      const depth = audio.createGain();
      depth.gain.value = 0.5;
      beat.connect(depth).connect(flutter.gain);
      flutter.connect(swelling(audio, into, at, { rise: 0.35, fall: 0.6, level: 0.8 }));
      const source = audio.createBufferSource();
      source.buffer = noise!;
      const low = audio.createBiquadFilter();
      low.type = 'lowpass';
      low.frequency.value = 230;
      source.connect(low).connect(flutter);
      source.start(at);
      source.stop(at + 1.5);
      beat.start(at);
      beat.stop(at + 1.5);
    }
  };

  return {
    /** Starts the sound, from a press or a drag: browsers allow it nowhere else. */
    wake() {
      if (!on || typeof AudioContext === 'undefined') return;
      if (!context) start((context = new AudioContext()));
      if (context.state === 'suspended') void context.resume();
    },

    set on(value: boolean) {
      on = value;
      if (context && out) out.gain.setTargetAtTime(value ? LOUD : 0, context.currentTime, 0.05);
    },

    play(sound: Sound) {
      if (!context || !out || !on || context.state === 'closed') return;
      const audio = context;
      const into = out;
      for (const each of HISSES[sound] ?? []) hiss(audio, into, each);
      const detune = sound === 'tick' ? 0.75 + Math.random() * 0.6 : 1;
      for (const each of NOTES[sound] ?? []) note(audio, into, each, detune);
      if (sound === 'purr') purr(audio, into);
    },

    destroy() {
      void context?.close();
      context = undefined;
    },
  };
}
