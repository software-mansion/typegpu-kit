import type { Cue } from './brew.ts';

/** Loudness of everything. */
const LEVEL = 0.55;
/** Notes in Hz of the cup that is served, struck like a small porcelain bell. */
const PRAISE = [523.25, 659.25, 783.99, 1046.5];
const VERDICT = [392, 466.16];

/** The stream, the bed and the boat, made as they sound. Silent where there is no `AudioContext`. */
export function createSounds() {
  let context: AudioContext | undefined;
  let out: GainNode | undefined;
  let splash: GainNode | undefined;
  let gurgle: GainNode | undefined;
  let deep: BiquadFilterNode | undefined;
  let next = 0;

  const start = () => {
    if (context || typeof AudioContext === 'undefined') return;
    context = new AudioContext();
    const { sampleRate, destination } = context;
    const limiter = context.createDynamicsCompressor();
    limiter.threshold.value = -16;
    limiter.ratio.value = 12;
    out = context.createGain();
    out.gain.value = 0;
    out.connect(limiter).connect(destination);

    const noise = context.createBuffer(1, sampleRate * 3, sampleRate);
    const samples = noise.getChannelData(0);
    for (let i = 0; i < samples.length; i++) samples[i] = Math.random() * 2 - 1;
    /** Endless noise through a filter, and the gain that lets it be heard. */
    const band = (
      ctx: AudioContext,
      to: AudioNode,
      type: BiquadFilterType,
      hz: number,
      q: number,
    ) => {
      const source = ctx.createBufferSource();
      source.buffer = noise;
      source.loop = true;
      const filter = ctx.createBiquadFilter();
      filter.type = type;
      filter.frequency.value = hz;
      filter.Q.value = q;
      const gain = ctx.createGain();
      gain.gain.value = 0;
      source.connect(filter).connect(gain).connect(to);
      source.start(0, Math.random() * 2);
      return { filter, gain };
    };
    splash = band(context, out, 'bandpass', 2600, 0.5).gain;
    const low = band(context, out, 'bandpass', 420, 1.4);
    gurgle = low.gain;
    deep = low.filter;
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
    /** Starts sound. Browsers allow it from a press or a drag. */
    wake() {
      start();
      if (context?.state === 'suspended') void context.resume();
    },

    /** Follows the pour, from 0 to 1, the water it has put in the filter, and the bloom's gas. */
    update(pouring: number, full: number, gas: number, on: boolean) {
      if (!context || !out || !splash || !gurgle || !deep) return;
      const now = context.currentTime;
      // It falls silent by itself if no frame follows, as in a hidden tab
      out.gain.cancelScheduledValues(now);
      out.gain.setTargetAtTime(on ? LEVEL : 0, now, 0.08);
      out.gain.setTargetAtTime(0, now + 0.4, 0.1);
      splash.gain.setTargetAtTime(pouring * 0.1, now, 0.06);
      gurgle.gain.setTargetAtTime(pouring * (0.25 + 0.3 * full), now, 0.09);
      // A vessel sounds higher as it fills
      deep.frequency.setTargetAtTime(330 + full * 420, now, 0.2);
      const pops = gas + pouring * 0.6;
      if (!on || pops < 0.05 || now < next) return;
      const pitch = 260 + Math.random() * 520;
      note(pitch, pitch * 1.7, 0.05 * Math.min(1, pops), 0.05);
      next = now + (0.3 + Math.random()) / (22 * pops);
    },

    /** Marks a turn in the story. `praise` picks how the cup is served. */
    cue(cue: Cue, praise: boolean) {
      if (cue === 'float') note(180, 96, 0.3, 0.16);
      if (cue === 'launch') {
        note(120, 62, 0.42, 0.34);
        note(240, 330, 0.08, 0.3, 0.1);
      }
      if (cue === 'dose') note(150, 90, 0.18, 0.2);
      if (cue !== 'serve') return;
      for (const [k, hz] of (praise ? PRAISE : VERDICT).entries()) {
        note(hz, hz, 0.12, 1.3, k * 0.11);
        note(hz * 2.76, hz * 2.76, 0.02, 0.5, k * 0.11);
      }
    },

    destroy() {
      void context?.close();
      context = undefined;
    },
  };
}
