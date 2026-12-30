// The rustle of cotton and the small voice under it, made with Web Audio on the first touch

export type Sound = 'pop' | 'hello' | 'eep' | 'whoosh' | 'count';

/** Makes the sound, silent until `wake`, and forever where there is no Web Audio. */
export function createAudio() {
  let context: AudioContext | undefined;
  let master: GainNode | undefined;
  let rustle: { gain: GainNode; filter: BiquadFilterNode } | undefined;
  let hiss: AudioBuffer | undefined;
  let volume = 0.7;

  /** A soft tone that slides from one pitch to another. */
  const tone = (from: number, to: number, length: number, loud: number, wobble = 0, wait = 0) => {
    if (!context || !master) return;
    const start = context.currentTime + wait;
    const voice = context.createOscillator();
    const gain = context.createGain();
    voice.frequency.setValueAtTime(from, start);
    voice.frequency.exponentialRampToValueAtTime(to, start + length * 0.7);
    gain.gain.setValueAtTime(0, start);
    gain.gain.linearRampToValueAtTime(loud, start + Math.min(0.05, length * 0.3));
    gain.gain.exponentialRampToValueAtTime(1e-3, start + length);
    voice.connect(gain).connect(master);
    if (wobble > 0) {
      const shake = context.createOscillator();
      const depth = context.createGain();
      shake.frequency.value = 6.2;
      depth.gain.value = wobble;
      shake.connect(depth).connect(voice.frequency);
      shake.start(start);
      shake.stop(start + length);
    }
    voice.start(start);
    voice.stop(start + length);
  };

  /** A breath of air. */
  const gust = (length: number, loud: number) => {
    if (!context || !master || !hiss) return;
    const start = context.currentTime;
    const air = context.createBufferSource();
    const filter = context.createBiquadFilter();
    const gain = context.createGain();
    air.buffer = hiss;
    filter.type = 'bandpass';
    filter.Q.value = 0.8;
    filter.frequency.setValueAtTime(400, start);
    filter.frequency.exponentialRampToValueAtTime(1600, start + length * 0.4);
    filter.frequency.exponentialRampToValueAtTime(300, start + length);
    gain.gain.setValueAtTime(0, start);
    gain.gain.linearRampToValueAtTime(loud, start + length * 0.35);
    gain.gain.linearRampToValueAtTime(0, start + length);
    air.connect(filter).connect(gain).connect(master);
    air.start(start);
    air.stop(start + length);
  };

  const sounds: Record<Sound, () => void> = {
    pop() {
      tone(170, 520, 0.16, 0.3);
      gust(0.5, 0.25);
    },
    hello() {
      tone(430, 610, 0.42, 0.12, 9);
      tone(600, 480, 0.6, 0.12, 12, 0.34);
    },
    eep: () => tone(700, 1050, 0.18, 0.12, 20),
    whoosh: () => gust(0.7, 0.4),
    count() {
      tone(660, 655, 0.35, 0.14);
      tone(990, 985, 0.5, 0.1, 0, 0.09);
    },
  };

  return {
    /** Starts the audio. Call it from a press or a drag, which browsers ask for. */
    wake() {
      if (typeof AudioContext === 'undefined') return;
      if (context) {
        if (context.state === 'suspended') void context.resume();
        return;
      }
      context = new AudioContext();
      master = context.createGain();
      master.gain.value = volume;
      const limiter = context.createDynamicsCompressor();
      limiter.threshold.value = -14;
      limiter.ratio.value = 12;
      master.connect(limiter).connect(context.destination);

      const { sampleRate } = context;
      hiss = context.createBuffer(1, sampleRate * 2, sampleRate);
      const samples = hiss.getChannelData(0);
      for (let i = 0; i < samples.length; i++) samples[i] = Math.random() * 2 - 1;
      const cloth = context.createBufferSource();
      cloth.buffer = hiss;
      cloth.loop = true;
      const filter = context.createBiquadFilter();
      filter.type = 'bandpass';
      filter.Q.value = 0.6;
      const gain = context.createGain();
      gain.gain.value = 0;
      cloth.connect(filter).connect(gain).connect(master);
      cloth.start();
      rustle = { gain, filter };
    },
    play(sound: Sound) {
      sounds[sound]();
    },
    /** Rustles as loudly as the cloth is `quick`, in units a second. */
    move(quick: number) {
      if (!context || !rustle) return;
      const level = Math.min(quick / 14, 1);
      const { gain } = rustle.gain;
      const now = context.currentTime;
      gain.cancelScheduledValues(now);
      gain.setTargetAtTime(level * level * 0.16, now, 0.05);
      // Falls silent by itself when no frame follows
      gain.setTargetAtTime(0, now + 0.15, 0.08);
      const { frequency } = rustle.filter;
      frequency.cancelScheduledValues(now);
      frequency.setTargetAtTime(1400 + level * 2600, now, 0.08);
    },
    volume(value: number) {
      volume = value;
      if (context && master) master.gain.setTargetAtTime(value, context.currentTime, 0.05);
    },
    destroy() {
      void context?.close();
      context = undefined;
    },
  };
}
