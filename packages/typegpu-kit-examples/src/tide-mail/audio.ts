// The surf, a finger through sand and a crab's feet, all made from noise. Silent until a touch,
// and wherever there is no Web Audio

/** What the beach is doing, from 0 to 1. */
export interface Sounding {
  /** How hard a wave runs, and how much of it fizzes on the sand. */
  readonly surge: number;
  readonly fizz: number;
  readonly scratch: number;
  readonly crab: number;
}

const LOUD = 0.5;

export function createAudio() {
  let context: AudioContext | undefined;
  let master: GainNode | undefined;
  let voices: ((sounding: Sounding, now: number) => void)[] = [];
  let on = true;

  const start = () => {
    if (context) return void context.resume();
    if (typeof AudioContext === 'undefined') return;
    context = new AudioContext();
    const made = context;
    const limiter = new DynamicsCompressorNode(made, { threshold: -14, ratio: 12, release: 0.2 });
    master = new GainNode(made, { gain: 0 });
    master.connect(limiter).connect(made.destination);
    master.gain.setTargetAtTime(on ? LOUD : 0, made.currentTime, 0.4);

    // Four seconds of noise, pinker than white, that every voice filters
    const noise = made.createBuffer(1, made.sampleRate * 4, made.sampleRate);
    const samples = noise.getChannelData(0);
    let low = 0;
    for (let i = 0; i < samples.length; i++) {
      const white = Math.random() * 2 - 1;
      low = low * 0.96 + white * 0.04;
      samples[i] = white * 0.35 + low * 2.4;
    }

    const voice = (
      type: BiquadFilterType,
      quality: number,
      set: (sounding: Sounding) => { gain: number; frequency: number },
      ease: number,
    ) => {
      const source = new AudioBufferSourceNode(made, { buffer: noise, loop: true });
      const filter = new BiquadFilterNode(made, { type, Q: quality });
      const gain = new GainNode(made, { gain: 0 });
      source.connect(filter).connect(gain).connect(master!);
      source.start(0, Math.random() * 4);
      voices.push((sounding, now) => {
        const { gain: level, frequency } = set(sounding);
        gain.gain.setTargetAtTime(level, now, ease);
        filter.frequency.setTargetAtTime(frequency, now, ease);
      });
    };
    voice(
      'lowpass',
      0.4,
      ({ surge }) => ({ gain: 0.1 + surge * 0.55, frequency: 240 + surge * 900 }),
      0.22,
    );
    voice(
      'bandpass',
      0.5,
      ({ surge }) => ({ gain: surge * 0.3, frequency: 700 + surge * 1500 }),
      0.16,
    );
    voice('highpass', 0.3, ({ fizz }) => ({ gain: 0.004 + fizz * 0.07, frequency: 4200 }), 0.3);
    voice(
      'bandpass',
      1.1,
      ({ scratch }) => ({ gain: scratch * 0.34, frequency: 1500 + scratch * 1400 }),
      0.025,
    );
    voice('bandpass', 7, ({ crab }) => ({ gain: crab * 0.3, frequency: 3100 }), 0.006);
  };

  return {
    /** Call from a touch, which is when browsers allow sound. */
    start,
    set on(next: boolean) {
      on = next;
      if (context) master?.gain.setTargetAtTime(on ? LOUD : 0, context.currentTime, 0.1);
    },
    update(sounding: Sounding) {
      if (!context) return;
      for (const voice of voices) voice(sounding, context.currentTime);
    },
    destroy() {
      voices = [];
      void context?.close();
      context = undefined;
    },
  };
}
