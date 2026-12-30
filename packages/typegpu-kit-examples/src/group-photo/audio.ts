import type { Mood } from './moods.ts';

/** One voice's pitch from start to end as shares of its own, its length and how often it repeats. */
interface Call {
  readonly from: number;
  readonly to: number;
  readonly seconds: number;
  readonly times: number;
  /** Middle of the mouth's resonance in hertz, from start to end. */
  readonly vowel: readonly [number, number];
}
const CALLS: Record<Mood, Call> = {
  calm: { from: 1, to: 1, seconds: 0.2, times: 1, vowel: [500, 500] },
  yawn: { from: 1.25, to: 0.6, seconds: 1.3, times: 1, vowel: [900, 380] },
  laugh: { from: 1.35, to: 1.1, seconds: 0.11, times: 4, vowel: [950, 800] },
  love: { from: 0.95, to: 1.2, seconds: 0.7, times: 1, vowel: [620, 980] },
  gasp: { from: 1.1, to: 1.7, seconds: 0.22, times: 1, vowel: [700, 1200] },
  sulk: { from: 0.9, to: 0.72, seconds: 0.5, times: 1, vowel: [330, 260] },
};
/** Voices that answer, the pitches they have in hertz and the most of them within a tile's reach. */
const VOICES = 9;
const PITCHES = [220, 262, 330, 392, 175, 294, 440, 196, 349];
/** Hyperbolic distance from one ring of neighbours to the next. */
const RING = 1.53;

/** Small voices that catch a mood one after another, quieter the farther they are. */
export function createChorus() {
  let context: AudioContext | undefined;
  let out: AudioNode | undefined;

  const voice = (call: Call, at: number, pitch: number, loudness: number, pan: number) => {
    const audio = context!;
    const tone = new OscillatorNode(audio, { type: 'sawtooth' });
    const mouth = new BiquadFilterNode(audio, { type: 'bandpass', Q: 3.5 });
    const gain = new GainNode(audio, { gain: 0 });
    const place = new StereoPannerNode(audio, { pan });
    const { from, to, seconds, times, vowel } = call;
    const gap = seconds * 1.35;
    for (let i = 0; i < times; i++) {
      const t = at + i * gap;
      const lower = 1 - i * 0.07;
      tone.frequency.setValueAtTime(pitch * from * lower, t);
      tone.frequency.exponentialRampToValueAtTime(pitch * to * lower, t + seconds);
      mouth.frequency.setValueAtTime(vowel[0], t);
      mouth.frequency.linearRampToValueAtTime(vowel[1], t + seconds);
      gain.gain.setValueAtTime(0, t);
      gain.gain.linearRampToValueAtTime(loudness, t + Math.min(0.03, seconds * 0.3));
      gain.gain.linearRampToValueAtTime(0, t + seconds);
    }
    tone.connect(mouth).connect(gain).connect(place).connect(out!);
    tone.start(at);
    tone.stop(at + times * gap + 0.05);
  };

  return {
    /** Lets a mood be heard as it spreads at `speed`. Does nothing without Web Audio. */
    sing(mood: Mood, speed: number) {
      if (typeof AudioContext === 'undefined') return;
      if (!context) {
        context = new AudioContext();
        out = new DynamicsCompressorNode(context, { threshold: -18, ratio: 12, release: 0.2 });
        out.connect(context.destination);
      }
      void context.resume();
      for (let i = 0; i < VOICES; i++) {
        const ring = i === 0 ? 0 : i < 4 ? 1 : 2;
        const late = (ring * RING) / speed + (i % 3) * 0.13;
        const loudness = 0.32 / (1 + ring * 1.4);
        voice(
          CALLS[mood],
          context.currentTime + 0.02 + late,
          PITCHES[i]!,
          loudness,
          ((i % 5) - 2) * 0.35,
        );
      }
    },
    destroy() {
      void context?.close();
      context = undefined;
    },
  };
}
