// The call's sounds, made as they play: a mumble for every word, a honk, a roar and soft clicks

/** Loudness of everything together. */
const VOLUME = 0.3;
const VOWELS = {
  A: [760, 1250],
  E: [480, 1900],
  I: [330, 2200],
  O: [500, 900],
  U: [350, 800],
} as const;

/**
 * The voices. Silent until `wake`, which a press calls, since browsers start audio only for one,
 * and where there is no `AudioContext`.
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
    limiter.threshold.value = -14;
    limiter.ratio.value = 12;
    out = context.createGain();
    out.gain.value = on ? VOLUME : 0;
    out.connect(limiter).connect(context.destination);
    hiss = context.createBuffer(1, context.sampleRate, context.sampleRate);
    const samples = hiss.getChannelData(0);
    for (let i = 0; i < samples.length; i++) samples[i] = Math.random() * 2 - 1;
  };

  /** A loudness that swells to `peak` and dies away over `fall` seconds. */
  const swell = (at: number, peak: number, attack: number, fall: number) => {
    const gain = context!.createGain();
    gain.gain.setValueAtTime(0.0001, at);
    gain.gain.exponentialRampToValueAtTime(peak, at + attack);
    gain.gain.exponentialRampToValueAtTime(0.0001, at + attack + fall);
    gain.connect(out!);
    return gain;
  };

  /** One syllable: a buzz through the two resonances of its vowel. */
  const syllable = (pitch: number, vowel: keyof typeof VOWELS, delay: number, peak: number) => {
    if (!context) return;
    const at = context.currentTime + delay;
    const loud = swell(at, peak, 0.02, 0.13);
    const voice = context.createOscillator();
    voice.type = 'sawtooth';
    voice.frequency.setValueAtTime(pitch * 1.08, at);
    voice.frequency.exponentialRampToValueAtTime(pitch * 0.92, at + 0.15);
    for (const [i, frequency] of VOWELS[vowel].entries()) {
      const mouth = context.createBiquadFilter();
      mouth.type = 'bandpass';
      mouth.frequency.value = frequency;
      mouth.Q.value = 5 + i * 3;
      voice.connect(mouth).connect(loud);
    }
    voice.start(at);
    voice.stop(at + 0.2);
  };

  const blow = (from: number, to: number, peak: number, attack: number, fall: number) => {
    if (!context || !on || !hiss) return;
    const at = context.currentTime;
    const noise = context.createBufferSource();
    noise.buffer = hiss;
    noise.loop = true;
    const band = context.createBiquadFilter();
    band.type = 'lowpass';
    band.frequency.setValueAtTime(from, at);
    band.frequency.exponentialRampToValueAtTime(to, at + attack + fall);
    noise.connect(band).connect(swell(at, peak, attack, fall));
    noise.start(at);
    noise.stop(at + attack + fall + 0.1);
  };

  const tone = (from: number, to: number, peak: number, fall: number) => {
    if (!context || !on) return;
    const at = context.currentTime;
    const voice = context.createOscillator();
    voice.type = 'triangle';
    voice.frequency.setValueAtTime(from, at);
    voice.frequency.exponentialRampToValueAtTime(to, at + fall);
    voice.connect(swell(at, peak, 0.006, fall));
    voice.start(at);
    voice.stop(at + fall + 0.1);
  };

  return {
    wake,
    /** Plays sounds, or none. */
    set on(value: boolean) {
      on = value;
      if (out) out.gain.value = on ? VOLUME : 0;
    },
    /** Mumbles a word at `pitch`, a syllable for each of its vowels. */
    word(word: string, pitch: number, muted: boolean) {
      if (!context || !on) return;
      if (muted) {
        blow(300, 180, 0.12, 0.02, 0.1);
        return;
      }
      const vowels = Array.from(word).filter((c): c is keyof typeof VOWELS => c in VOWELS);
      vowels
        .slice(0, 3)
        .forEach((vowel, i) => syllable(pitch * (1 + 0.06 * (i % 2)), vowel, i * 0.11, 0.5));
    },
    honk() {
      if (!on) return;
      syllable(310, 'O', 0, 1);
      syllable(250, 'O', 0.02, 0.8);
      syllable(290, 'A', 0.1, 0.7);
    },
    roar() {
      blow(1400, 120, 1, 0.05, 1);
      tone(120, 45, 0.9, 0.9);
      for (let i = 0; i < 5; i++) if (on) syllable(78 + i * 5, 'A', i * 0.1, 0.6);
    },
    /** A mic switched on or off. */
    click(up: boolean) {
      tone(up ? 520 : 700, up ? 700 : 480, 0.3, 0.07);
    },
    destroy() {
      void context?.close();
      context = undefined;
    },
  };
}
