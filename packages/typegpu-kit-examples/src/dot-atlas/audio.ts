// Plucks that rise for ever: each step of the zoom plays the next note of a scale in several
// octaves at once, loudest in the middle, so the highest fades out as a new lowest fades in

/** Semitones over an octave, one note a step. */
const SCALE = [0, 2, 4, 7, 9];
const LOWEST = 65.4;
const OCTAVES = 6;
const VOLUME = 0.16;

interface Voice {
  readonly frequency: number;
  readonly gain: number;
  readonly seconds: number;
  readonly type?: OscillatorType;
  /** Frequency it glides to. */
  readonly to?: number;
}

/** Sound from the first touch on. Silent where the platform has no `AudioContext`. */
export function createAudio() {
  let context: AudioContext | undefined;
  let output: AudioNode | undefined;
  let on = true;

  const play = ({ frequency, gain, seconds, type = 'sine', to }: Voice) => {
    if (!context || !output || !on || context.state !== 'running') return;
    const now = context.currentTime;
    const source = context.createOscillator();
    const level = context.createGain();
    source.type = type;
    source.frequency.setValueAtTime(frequency, now);
    if (to) source.frequency.exponentialRampToValueAtTime(to, now + seconds);
    level.gain.setValueAtTime(0, now);
    level.gain.linearRampToValueAtTime(gain * VOLUME, now + 0.012);
    level.gain.exponentialRampToValueAtTime(1e-4, now + seconds);
    source.connect(level).connect(output);
    source.start(now);
    source.stop(now + seconds);
  };

  return {
    set on(value: boolean) {
      on = value;
    },

    /** Starts the sound. Browsers allow it only from a press or a key. */
    wake() {
      if (typeof AudioContext === 'undefined') return;
      if (!context) {
        context = new AudioContext();
        const limiter = context.createDynamicsCompressor();
        limiter.threshold.value = -14;
        limiter.ratio.value = 12;
        limiter.connect(context.destination);
        output = limiter;
      }
      if (context.state === 'suspended') void context.resume();
    },

    /** The dots split: note `step` of the endless scale. */
    split(step: number) {
      const note = ((step % SCALE.length) + SCALE.length) % SCALE.length;
      // Over five notes each octave's voice moves up into the next one's place
      const place = note / SCALE.length;
      for (let k = 0; k < OCTAVES; k++) {
        const height = (k + place) / OCTAVES;
        const gain = Math.exp(-(((height - 0.45) / 0.2) ** 2)) * 0.5;
        play({
          frequency: LOWEST * 2 ** (k + SCALE[note] / 12),
          gain,
          seconds: 0.5,
          type: 'triangle',
        });
      }
    },

    /** The pin lands. */
    land() {
      play({ frequency: 620, to: 180, gain: 0.7, seconds: 0.12 });
    },

    /** A dot turned out to be a world. */
    arrive() {
      play({ frequency: 98, to: 65, gain: 1, seconds: 1.1 });
      play({ frequency: 392, gain: 0.3, seconds: 1.6 });
      play({ frequency: 587, gain: 0.2, seconds: 1.8 });
    },

    destroy() {
      void context?.close();
      context = undefined;
    },
  };
}
