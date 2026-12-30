// A ratchet and a music box. Every tooth clicks, and every other one plucks the next note of the
// tune, so the crank is its tempo and turning back plays it backwards

/**
 * The tune in semitones over the root, one entry per plucked tooth; `null` rests. Its 40 entries
 * are the 80 teeth that the idle show gains, so it repeats with the show.
 */
const TUNE = [
  0,
  7,
  12,
  16,
  14,
  12,
  7,
  null,
  9,
  12,
  17,
  16,
  14,
  null,
  11,
  7,
  0,
  7,
  12,
  19,
  17,
  16,
  12,
  null,
  14,
  11,
  7,
  11,
  12,
  null,
  7,
  4,
  5,
  9,
  12,
  17,
  16,
  14,
  11,
  null,
] as const;
/** Low notes under the start of each bar. */
const BASS = [-12, -7, -12, -5, -7] as const;
/** The root, C5, in hertz. */
const ROOT = 523.25;
const LOUD = 0.5;

const wrap = (i: number, n: number) => ((i % n) + n) % n;

export function createAudio() {
  let context: AudioContext | undefined;
  let master: GainNode | undefined;
  let noise: AudioBuffer | undefined;
  let last = 0;
  let drawnIn = false;

  const pluck = (semitones: number, when: number, loud: number) => {
    const pitch = ROOT * 2 ** (semitones / 12);
    // A steel tine: its pitch, and an overtone out of tune that dies at once
    for (const [ratio, share, fade] of [
      [1, 1, 1.5],
      [2.76, 0.32, 0.35],
      [5.4, 0.12, 0.12],
    ] as const) {
      const tine = context!.createOscillator();
      const gain = context!.createGain();
      tine.frequency.value = pitch * ratio;
      gain.gain.setValueAtTime(0, when);
      gain.gain.linearRampToValueAtTime(loud * share, when + 0.004);
      gain.gain.exponentialRampToValueAtTime(0.0001, when + fade);
      tine.connect(gain).connect(master!);
      tine.start(when);
      tine.stop(when + fade);
    }
  };

  const hiss = (when: number, length: number, loud: number, from: number, to: number) => {
    const source = context!.createBufferSource();
    const filter = context!.createBiquadFilter();
    const gain = context!.createGain();
    source.buffer = noise!;
    filter.type = 'bandpass';
    filter.Q.value = 1.4;
    filter.frequency.setValueAtTime(from, when);
    filter.frequency.exponentialRampToValueAtTime(to, when + length);
    gain.gain.setValueAtTime(0, when);
    gain.gain.linearRampToValueAtTime(loud, when + Math.min(length * 0.3, 0.2));
    gain.gain.exponentialRampToValueAtTime(0.0001, when + length);
    source.connect(filter).connect(gain).connect(master!);
    source.start(when, Math.random() * 0.4, length);
  };

  const ready = () => context !== undefined && context.state === 'running';

  return {
    /** Starts the sound, from a press or a drag, where there is any. */
    wake() {
      if (typeof AudioContext === 'undefined') return;
      if (!context) {
        context = new AudioContext();
        const limiter = context.createDynamicsCompressor();
        limiter.threshold.value = -14;
        limiter.ratio.value = 12;
        master = context.createGain();
        master.gain.value = LOUD;
        master.connect(limiter).connect(context.destination);
        noise = context.createBuffer(1, context.sampleRate, context.sampleRate);
        const samples = noise.getChannelData(0);
        for (let i = 0; i < samples.length; i++) samples[i] = Math.random() * 2 - 1;
      }
      if (context.state === 'suspended') void context.resume();
    },

    /** Clicks past a tooth, and plucks the tune's note on every other one. */
    tooth(tooth: number, way: number) {
      if (!ready()) return;
      // Teeth that pass within one frame click one after another, as far as an ear can follow
      const now = context!.currentTime;
      const when = Math.max(now, last + 0.014);
      if (when > now + 0.06) return;
      last = when;
      hiss(when, 0.018, way > 0 ? 0.16 : 0.1, way > 0 ? 3600 : 2500, 1500);
      if (tooth % 2) return;
      const beat = tooth / 2;
      const note = TUNE[wrap(beat, TUNE.length)];
      if (note !== null && note !== undefined) pluck(note, when, way > 0 ? 0.2 : 0.11);
      if (wrap(beat, 8) === 0) pluck(BASS[wrap(beat / 8, BASS.length)]!, when, 0.2);
    },

    /** Follows the world: a rush of air as the screen takes it back, and a plop as it closes. */
    world(unwinding: boolean, risen: number) {
      if (!ready()) return;
      const when = context!.currentTime;
      if (unwinding && !drawnIn && risen > 0.3) {
        drawnIn = true;
        hiss(when, 0.8, 0.22, 380, 2600);
      }
      if (drawnIn && risen < 0.06) {
        drawnIn = false;
        const drop = context!.createOscillator();
        const gain = context!.createGain();
        drop.frequency.setValueAtTime(240, when);
        drop.frequency.exponentialRampToValueAtTime(760, when + 0.09);
        gain.gain.setValueAtTime(0, when);
        gain.gain.linearRampToValueAtTime(0.3, when + 0.008);
        gain.gain.exponentialRampToValueAtTime(0.0001, when + 0.14);
        drop.connect(gain).connect(master!);
        drop.start(when);
        drop.stop(when + 0.15);
      }
    },

    destroy() {
      void context?.close();
      context = undefined;
    },
  };
}
