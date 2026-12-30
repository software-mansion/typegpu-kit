/** Sounds the page makes: its jersey straining, the roll's clicks, its hooks and its snap. */
export type Noise = 'click' | 'pop' | 'snap' | 'fall';

/**
 * Sound made on the spot, from the first touch on. Without the Web Audio API, as in tests and on
 * React Native, it does nothing.
 */
export function createAudio() {
  let context: AudioContext | undefined;
  let out: GainNode | undefined;
  let noise: AudioBuffer | undefined;
  let strain: { filter: BiquadFilterNode; gain: GainNode } | undefined;
  let on = true;
  let pulled = 0;

  const open = () => {
    if (context || !on || typeof AudioContext === 'undefined') return;
    context = new AudioContext();
    const limiter = new DynamicsCompressorNode(context, {
      threshold: -14,
      ratio: 12,
      release: 0.12,
    });
    out = new GainNode(context, { gain: 0.7 });
    out.connect(limiter).connect(context.destination);

    noise = context.createBuffer(1, context.sampleRate, context.sampleRate);
    const samples = noise.getChannelData(0);
    let brown = 0;
    for (let i = 0; i < samples.length; i++) {
      brown = brown * 0.86 + (Math.random() * 2 - 1) * 0.3;
      samples[i] = brown;
    }
    const cloth = new AudioBufferSourceNode(context, { buffer: noise, loop: true });
    const filter = new BiquadFilterNode(context, { type: 'bandpass', frequency: 300, Q: 1.4 });
    const gain = new GainNode(context, { gain: 0 });
    cloth.connect(filter).connect(gain).connect(out);
    cloth.start();
    strain = { filter, gain };
  };

  /** A burst of noise through a filter that falls from `from` to `to` hertz. */
  const burst = (from: number, to: number, seconds: number, loud: number, sharp = 1) => {
    if (!context || !out || !noise) return;
    const now = context.currentTime;
    const source = new AudioBufferSourceNode(context, { buffer: noise, loop: true });
    const filter = new BiquadFilterNode(context, { type: 'bandpass', frequency: from, Q: sharp });
    const gain = new GainNode(context, { gain: 0 });
    filter.frequency.exponentialRampToValueAtTime(to, now + seconds);
    gain.gain.linearRampToValueAtTime(loud, now + 0.004);
    gain.gain.exponentialRampToValueAtTime(0.0005, now + seconds);
    source.connect(filter).connect(gain).connect(out);
    source.start(now, Math.random() * 0.8);
    source.stop(now + seconds);
  };

  /** A short tone that slides from `from` to `to` hertz. */
  const tone = (from: number, to: number, seconds: number, loud: number) => {
    if (!context || !out) return;
    const now = context.currentTime;
    const source = new OscillatorNode(context, { type: 'triangle', frequency: from });
    const gain = new GainNode(context, { gain: 0 });
    source.frequency.exponentialRampToValueAtTime(to, now + seconds);
    gain.gain.linearRampToValueAtTime(loud, now + 0.003);
    gain.gain.exponentialRampToValueAtTime(0.0005, now + seconds);
    source.connect(gain).connect(out);
    source.start(now);
    source.stop(now + seconds);
  };

  return {
    /** Starts the sound. Call it from a touch, which browsers ask for. */
    open,
    set(sound: boolean) {
      on = sound;
      if (context && out) out.gain.setTargetAtTime(sound ? 0.7 : 0, context.currentTime, 0.02);
    },
    /** How hard the cloth is pulled, from 0. */
    pull(hard: number) {
      if (!on || !context || !strain || hard === pulled) return;
      pulled = hard;
      const t = context.currentTime;
      strain.gain.gain.setTargetAtTime(Math.min(hard * 0.5, 0.35), t, 0.05);
      strain.filter.frequency.setTargetAtTime(260 + hard * 1500, t, 0.05);
    },
    play(what: Noise, how = 1) {
      if (!on || how < 0.02) return;
      if (what === 'click') {
        burst(2600 + how * 500, 1400, 0.035, 0.5, 5);
      } else if (what === 'pop') {
        tone(320 + how * 380, 130, 0.09, 0.5);
        burst(3200, 900, 0.05, 0.4, 2);
      } else if (what === 'snap') {
        burst(1800, 160, 0.34, 1.4 * how, 0.8);
        tone(150, 48, 0.22, 0.7 * how);
      } else {
        burst(900, 120, 0.8, 0.8, 0.7);
      }
    },
    destroy() {
      void context?.close();
      context = undefined;
    },
  };
}
