/** How loud each part is, before the limiter. */
const LEVEL = { sizzle: 0.05, pop: 0.09, bell: 0.12, glug: 0.22 };
const NOISE_SECONDS = 2;

/**
 * The kitchen: a sizzle that brightens with the heat, pops of oil, a glug as the yolk breaks and
 * a timer's bell. Silent until `wake`, which a press or drag may call, and without Web Audio.
 */
export function createAudio() {
  let context: AudioContext | undefined;
  let out: GainNode | undefined;
  let noise: AudioBuffer | undefined;
  let sizzle: { gain: GainNode; filter: BiquadFilterNode } | undefined;
  let nextPop = 0;

  const burst = (kind: BiquadFilterType, frequency: number, level: number, seconds: number) => {
    if (!context || !out || !noise) return;
    const now = context.currentTime;
    const source = new AudioBufferSourceNode(context, { buffer: noise });
    const filter = new BiquadFilterNode(context, { type: kind, frequency, Q: 4 });
    const gain = new GainNode(context, { gain: 0 });
    gain.gain.linearRampToValueAtTime(level, now + 0.003);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + seconds);
    source.connect(filter).connect(gain).connect(out);
    source.start(now, Math.random() * (NOISE_SECONDS - seconds), seconds);
  };

  const tone = (from: number, to: number, level: number, seconds: number, delay = 0) => {
    if (!context || !out) return;
    const at = context.currentTime + delay;
    const source = new OscillatorNode(context, { frequency: from });
    const gain = new GainNode(context, { gain: 0 });
    source.frequency.setValueAtTime(from, at);
    source.frequency.exponentialRampToValueAtTime(to, at + seconds * 0.6);
    gain.gain.setValueAtTime(0, at);
    gain.gain.linearRampToValueAtTime(level, at + 0.008);
    gain.gain.exponentialRampToValueAtTime(0.0001, at + seconds);
    source.connect(gain).connect(out);
    source.start(at);
    source.stop(at + seconds);
  };

  return {
    wake() {
      if (typeof AudioContext === 'undefined') return;
      if (context) {
        void context.resume();
        return;
      }
      context = new AudioContext();
      const limiter = new DynamicsCompressorNode(context, { threshold: -14, ratio: 12 });
      out = new GainNode(context, { gain: 1 });
      out.connect(limiter).connect(context.destination);
      noise = context.createBuffer(1, context.sampleRate * NOISE_SECONDS, context.sampleRate);
      const samples = noise.getChannelData(0);
      for (let i = 0; i < samples.length; i++) samples[i] = Math.random() * 2 - 1;
      const source = new AudioBufferSourceNode(context, { buffer: noise, loop: true });
      const filter = new BiquadFilterNode(context, { type: 'bandpass', frequency: 4000, Q: 0.5 });
      const gain = new GainNode(context, { gain: 0 });
      source.connect(filter).connect(gain).connect(out);
      source.start();
      sizzle = { gain, filter };
    },

    /** Follows the pan: `heat` from 0 to 1, and whether to sound at all. */
    update(dt: number, heat: number, on: boolean) {
      if (!context || !sizzle || !out) return;
      const now = context.currentTime;
      out.gain.setTargetAtTime(on ? 1 : 0, now, 0.05);
      // It dies away unless the next frame renews it
      const { gain } = sizzle.gain;
      gain.cancelScheduledValues(now);
      gain.setTargetAtTime(LEVEL.sizzle * (0.25 + 0.75 * heat), now, 0.3);
      gain.setTargetAtTime(0, now + 0.4, 0.1);
      sizzle.filter.frequency.setTargetAtTime(2600 + 4200 * heat, now, 0.3);
      nextPop -= dt * (0.4 + heat);
      if (nextPop < 0) {
        nextPop = 0.05 + Math.random() * 0.4;
        burst('bandpass', 1800 + Math.random() * 5000, LEVEL.pop * Math.random(), 0.03);
      }
    },

    /** The yolk gives way. */
    glug() {
      tone(210, 62, LEVEL.glug, 0.34);
      tone(150, 48, LEVEL.glug * 0.7, 0.5, 0.16);
      burst('lowpass', 500, LEVEL.glug * 0.5, 0.25);
    },

    /** Time is up. */
    bell() {
      for (const [k, partial] of [1, 2.76, 5.4].entries()) {
        tone(1318 * partial, 1318 * partial, LEVEL.bell / (1 + k * 1.6), 1.6 / (1 + k * 0.6));
      }
    },

    destroy() {
      void context?.close();
      context = undefined;
    },
  };
}
