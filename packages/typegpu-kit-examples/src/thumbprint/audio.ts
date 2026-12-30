// The sound of it: wind on the way down, water that follows the flood, and a bell for the unlock

export type Sound = ReturnType<typeof createSound>;

/** Moves a gain, and lets it fade if the frames that follow it stop coming. */
const follow = (gain: AudioParam, value: number, now: number, ease: number) => {
  gain.cancelScheduledValues(now);
  gain.setTargetAtTime(value, now, ease);
  if (value > 0) gain.setTargetAtTime(0, now + 0.4, 0.2);
};

export function createSound() {
  let context: AudioContext | undefined;
  let water: { gain: GainNode; tone: BiquadFilterNode } | undefined;
  let wind: { gain: GainNode; tone: BiquadFilterNode } | undefined;
  let out: GainNode | undefined;
  let noise: AudioBuffer | undefined;
  let level = 0.6;

  const open = () => {
    if (context || typeof AudioContext === 'undefined') return;
    context = new AudioContext();
    const limiter = new DynamicsCompressorNode(context, {
      threshold: -14,
      ratio: 12,
      attack: 0.004,
    });
    out = new GainNode(context, { gain: level });
    out.connect(limiter).connect(context.destination);
    const { sampleRate } = context;
    const hiss = context.createBuffer(1, sampleRate * 3, sampleRate);
    noise = hiss;
    const data = hiss.getChannelData(0);
    let brown = 0;
    for (let i = 0; i < data.length; i++) {
      brown = (brown + 0.04 * (Math.random() * 2 - 1)) / 1.02;
      data[i] = brown * 4;
    }
    const bed = (type: BiquadFilterType, frequency: number, rate: number) => {
      const source = new AudioBufferSourceNode(context!, {
        buffer: hiss,
        loop: true,
        playbackRate: rate,
      });
      const tone = new BiquadFilterNode(context!, { type, frequency, Q: 0.6 });
      const gain = new GainNode(context!, { gain: 0 });
      source.connect(tone).connect(gain).connect(out!);
      source.start();
      return { gain, tone };
    };
    water = bed('bandpass', 700, 1.6);
    wind = bed('lowpass', 300, 0.7);
  };

  const close = () => {
    void context?.close().catch(() => undefined);
    context = undefined;
    out = water = wind = noise = undefined;
  };

  /** A burst of noise that falls in pitch, which small speakers play too. */
  const hush = (loud: number, long: number) => {
    if (!context || !out || !noise || context.state !== 'running') return;
    const at = context.currentTime;
    const tone = new BiquadFilterNode(context, { type: 'bandpass', frequency: 1500, Q: 0.7 });
    tone.frequency.exponentialRampToValueAtTime(300, at + long);
    const gain = new GainNode(context, { gain: loud });
    gain.gain.setValueAtTime(loud, at);
    gain.gain.exponentialRampToValueAtTime(0.0001, at + long);
    const source = new AudioBufferSourceNode(context, { buffer: noise, playbackRate: 1.8 });
    source.connect(tone).connect(gain).connect(out);
    source.start(at);
    source.stop(at + long);
  };

  const strike = (frequency: number, after: number, loud: number, long: number) => {
    // Notes for a clock that stands still would all sound once it runs
    if (!context || !out || context.state !== 'running') return;
    const at = context.currentTime + after;
    for (const [ratio, share] of [
      [1, 1],
      [2.76, 0.35],
      [5.4, 0.12],
    ] as const) {
      const gain = new GainNode(context, { gain: 0 });
      gain.gain.setValueAtTime(0, at);
      gain.gain.linearRampToValueAtTime(loud * share, at + 0.012);
      gain.gain.exponentialRampToValueAtTime(0.0001, at + long / ratio ** 0.6);
      const tone = new OscillatorNode(context, { frequency: frequency * ratio });
      tone.connect(gain).connect(out);
      tone.start(at);
      tone.stop(at + long);
    }
  };

  return {
    /** Opens the audio on a real press, as browsers ask, with a soft tick. */
    press() {
      try {
        open();
        void context?.resume().then(
          () => strike(196, 0, 0.12, 0.35),
          () => undefined,
        );
      } catch {
        // The country does without its sound
        close();
      }
    },
    /** Browsers count a lifted finger as a press where they do not count one that goes down. */
    release() {
      void context?.resume().catch(() => undefined);
    },
    /** The dam gives way. */
    burst() {
      strike(41, 0, 0.5, 1.1);
      strike(116, 0.02, 0.2, 0.5);
      hush(0.9, 0.7);
    },
    /** The dam cracks. */
    crack() {
      hush(0.5, 0.06);
      strike(610, 0, 0.05, 0.08);
    },
    unlock() {
      [392, 523.25, 659.25, 783.99].forEach((note, i) => strike(note, i * 0.11, 0.13, 2.6));
    },
    set volume(value: number) {
      level = value;
      if (context && out) out.gain.setTargetAtTime(value, context.currentTime, 0.05);
    },
    /** Follows the water's rush and the fall of the view, each from 0 to 1. */
    update(rush: number, fall: number) {
      if (!context || !water || !wind) return;
      const now = context.currentTime;
      follow(water.gain.gain, rush * 0.55, now, 0.25);
      water.tone.frequency.setTargetAtTime(420 + rush * 700, now, 0.3);
      follow(wind.gain.gain, fall * 0.7, now, 0.12);
      wind.tone.frequency.setTargetAtTime(200 + fall * 900, now, 0.12);
    },
    destroy: close,
  };
}
