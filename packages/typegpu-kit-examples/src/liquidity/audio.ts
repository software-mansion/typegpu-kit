/** Sounds the app makes besides its water. */
export type Noise = 'key' | 'bell' | 'splash' | 'whale' | 'crash' | 'stamp';

const LOUD = 0.65;

/**
 * Sound made on the spot, from the first touch on. Without the Web Audio API, as in tests and on
 * React Native, it does nothing.
 */
export function createAudio() {
  let context: AudioContext | undefined;
  let out: GainNode | undefined;
  let noise: AudioBuffer | undefined;
  let roar: { filter: BiquadFilterNode; gain: GainNode } | undefined;
  let brook: { filter: BiquadFilterNode; gain: GainNode } | undefined;
  let on = true;

  /** Noise that never stops, through a filter. */
  const stream = (type: BiquadFilterType, frequency: number, Q: number) => {
    const source = new AudioBufferSourceNode(context!, { buffer: noise!, loop: true });
    const filter = new BiquadFilterNode(context!, { type, frequency, Q });
    const gain = new GainNode(context!, { gain: 0 });
    source.connect(filter).connect(gain).connect(out!);
    source.start(0, Math.random() * 2);
    return { filter, gain };
  };

  const open = () => {
    if (context || !on || typeof AudioContext === 'undefined') return;
    context = new AudioContext();
    const limiter = new DynamicsCompressorNode(context, {
      threshold: -14,
      ratio: 12,
      release: 0.15,
    });
    out = new GainNode(context, { gain: LOUD });
    out.connect(limiter).connect(context.destination);
    noise = context.createBuffer(1, context.sampleRate * 3, context.sampleRate);
    const samples = noise.getChannelData(0);
    let brown = 0;
    for (let i = 0; i < samples.length; i++) {
      brown = brown * 0.9 + (Math.random() * 2 - 1) * 0.28;
      samples[i] = brown;
    }
    roar = stream('lowpass', 500, 0.4);
    brook = stream('bandpass', 1100, 1.6);
  };

  /** A tone that slides between two pitches. */
  const tone = (
    type: OscillatorType,
    start: number,
    end: number,
    seconds: number,
    loud: number,
    rise = 0.004,
  ) => {
    if (!context || !out) return;
    const now = context.currentTime;
    const source = new OscillatorNode(context, { type, frequency: start });
    const gain = new GainNode(context, { gain: 0 });
    source.frequency.exponentialRampToValueAtTime(end, now + seconds);
    gain.gain.linearRampToValueAtTime(loud, now + rise);
    gain.gain.exponentialRampToValueAtTime(0.0005, now + seconds);
    source.connect(gain).connect(out);
    source.start(now);
    source.stop(now + seconds);
  };

  /** Noise through a filter that falls between two pitches. */
  const burst = (start: number, end: number, seconds: number, loud: number) => {
    if (!context || !out || !noise) return;
    const now = context.currentTime;
    const source = new AudioBufferSourceNode(context, { buffer: noise, loop: true });
    const filter = new BiquadFilterNode(context, { type: 'lowpass', frequency: start, Q: 0.8 });
    const gain = new GainNode(context, { gain: 0 });
    filter.frequency.exponentialRampToValueAtTime(end, now + seconds);
    gain.gain.linearRampToValueAtTime(loud, now + 0.006);
    gain.gain.exponentialRampToValueAtTime(0.0005, now + seconds);
    source.connect(filter).connect(gain).connect(out);
    source.start(now, Math.random() * 2);
    source.stop(now + seconds);
  };

  return {
    /** Starts the sound. Call it from a touch, which browsers ask for. */
    open,
    set(sound: boolean) {
      on = sound;
      if (context && out) out.gain.setTargetAtTime(sound ? LOUD : 0, context.currentTime, 0.02);
    },
    /** How much water pours in, and how much leaves over the edge, from 0 to 1. */
    flow(pouring: number, leaving: number) {
      if (!context || !roar || !brook) return;
      const now = context.currentTime;
      roar.gain.gain.setTargetAtTime(leaving * 1.3, now, 0.12);
      roar.filter.frequency.setTargetAtTime(260 + leaving * 1500, now, 0.12);
      brook.gain.gain.setTargetAtTime(pouring * 0.7, now, 0.1);
      brook.filter.frequency.setTargetAtTime(800 + Math.random() * 900, now, 0.05);
    },
    play(what: Noise) {
      if (!on) return;
      if (what === 'key') {
        tone('triangle', 210, 90, 0.08, 0.5);
      } else if (what === 'bell') {
        for (const [pitch, loud] of [
          [880, 0.3],
          [1318, 0.2],
          [2217, 0.09],
        ] as const) {
          tone('sine', pitch, pitch * 0.997, 1.5, loud);
        }
      } else if (what === 'splash') {
        burst(5200, 300, 0.55, 1.1);
      } else if (what === 'whale') {
        tone('sine', 95, 230, 1.7, 0.6, 0.6);
        tone('triangle', 142, 330, 1.9, 0.14, 0.8);
      } else if (what === 'crash') {
        burst(7000, 90, 1.4, 1.6);
        tone('sine', 120, 28, 0.9, 1);
      } else {
        burst(1400, 120, 0.16, 1.6);
        tone('sine', 140, 48, 0.2, 1);
      }
    },
    destroy() {
      void context?.close();
      context = undefined;
    },
  };
}

export type Audio = ReturnType<typeof createAudio>;
