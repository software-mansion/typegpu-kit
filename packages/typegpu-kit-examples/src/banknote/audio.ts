// The note's sounds, made on the spot: a croak, coins, and the wheels ticking over

/** Plays nothing where there is no Web Audio, as on React Native and in tests. */
export function createAudio() {
  let context: AudioContext | undefined;
  let out: GainNode | undefined;
  let hiss: AudioBuffer | undefined;
  let ticked = 0;
  let muted = false;
  /** When the next tick may sound. */
  let quiet = 0;

  /** Makes the context on the first press, when a browser allows it. */
  const open = () => {
    if (muted || typeof AudioContext === 'undefined') return undefined;
    if (!context) {
      context = new AudioContext();
      const limiter = context.createDynamicsCompressor();
      limiter.threshold.value = -14;
      limiter.ratio.value = 12;
      out = context.createGain();
      out.gain.value = 0.5;
      out.connect(limiter).connect(context.destination);
      hiss = context.createBuffer(1, context.sampleRate / 4, context.sampleRate);
      const samples = hiss.getChannelData(0);
      for (let i = 0; i < samples.length; i++) samples[i] = Math.random() * 2 - 1;
    }
    if (context.state === 'suspended') void context.resume();
    return context;
  };

  /** A gain that rises softly to `level` and dies away `long` seconds after `at`. */
  const swell = (audio: AudioContext, at: number, level: number, long: number, rise = 0.006) => {
    const gain = audio.createGain();
    gain.gain.setValueAtTime(0, at);
    gain.gain.linearRampToValueAtTime(level, at + rise);
    gain.gain.exponentialRampToValueAtTime(0.0001, at + long);
    gain.connect(out!);
    return gain;
  };

  const tone = (audio: AudioContext, at: number, pitch: number, level: number, long: number) => {
    const voice = audio.createOscillator();
    voice.type = 'sine';
    voice.frequency.value = pitch;
    voice.connect(swell(audio, at, level, long));
    voice.start(at);
    voice.stop(at + long);
  };

  /** A throat's pulses: a low saw, chopped, through a wide mouth. */
  const croak = (audio: AudioContext, at: number, pitch: number, pulses: number, bend: number) => {
    const voice = audio.createOscillator();
    voice.type = 'sawtooth';
    const mouth = audio.createBiquadFilter();
    mouth.type = 'bandpass';
    mouth.Q.value = 3.5;
    const long = pulses * 0.034;
    voice.frequency.setValueAtTime(pitch, at);
    voice.frequency.linearRampToValueAtTime(pitch * bend, at + long);
    mouth.frequency.setValueAtTime(pitch * 4, at);
    mouth.frequency.linearRampToValueAtTime(pitch * 7 * bend, at + long);
    const throat = audio.createGain();
    throat.gain.setValueAtTime(0, at);
    for (let i = 0; i < pulses; i++) {
      const level = 0.75 * Math.sin(((i + 0.7) / (pulses + 0.4)) * Math.PI);
      throat.gain.linearRampToValueAtTime(level, at + i * 0.034 + 0.01);
      throat.gain.linearRampToValueAtTime(level * 0.08, at + i * 0.034 + 0.032);
    }
    throat.gain.linearRampToValueAtTime(0, at + long + 0.02);
    voice.connect(mouth).connect(throat).connect(out!);
    voice.start(at);
    voice.stop(at + long + 0.05);
  };

  const rustle = (audio: AudioContext, at: number, level: number, long: number, pitch: number) => {
    const source = audio.createBufferSource();
    source.buffer = hiss!;
    const paper = audio.createBiquadFilter();
    paper.type = 'bandpass';
    paper.frequency.value = pitch;
    paper.Q.value = 0.8;
    source.connect(paper).connect(swell(audio, at, level, long));
    source.start(at);
    source.stop(at + long);
  };

  return {
    set muted(value: boolean) {
      muted = value;
      if (value) void context?.suspend();
    },

    /** Money gone: a snap of paper and a low, falling croak. */
    spend() {
      const audio = open();
      if (!audio) return;
      const now = audio.currentTime + 0.01;
      rustle(audio, now, 0.35, 0.14, 2400);
      tone(audio, now + 0.1, 92, 0.5, 0.16);
      croak(audio, now + 0.24, 74, 9, 0.72);
    },

    /** Money in: three coins and a proud, rising croak. */
    deposit() {
      const audio = open();
      if (!audio) return;
      const now = audio.currentTime + 0.01;
      for (const [i, pitch] of [1318, 1760, 2093].entries()) {
        tone(audio, now + i * 0.07, pitch, 0.13, 0.4);
        tone(audio, now + i * 0.07, pitch * 2.76, 0.05, 0.16);
      }
      tone(audio, now + 0.1, 92, 0.4, 0.16);
      croak(audio, now + 0.24, 96, 11, 1.35);
    },

    /** A tick for each thousand the wheels pass, no faster than ears tell apart. */
    turn(shown: number) {
      const at = Math.floor(shown / 1000);
      if (!context || muted || at === ticked || context.state !== 'running') {
        ticked = at;
        return;
      }
      const now = context.currentTime;
      ticked = at;
      if (now < quiet) return;
      quiet = now + 0.032;
      rustle(context, now, 0.1, 0.022, 3200 + (at % 10) * 90);
    },
    destroy() {
      void context?.close();
      context = undefined;
    },
  };
}
