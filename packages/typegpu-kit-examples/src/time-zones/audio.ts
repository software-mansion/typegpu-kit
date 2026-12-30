// Soft wooden notes: each colleague has one, struck low as they drop off and high as they can
// join, so a drag through the day plays a tune, and a chord when it becomes an email

/** A pentatonic scale from west to east, in semitones over the root. */
const SCALE = [0, 2, 4, 7, 9, 12, 14, 16, 19];
const ROOT = 196;
/** The least seconds between two notes, so a fast drag ripples instead of clattering. */
const GAP = 0.035;

const pitchOf = (who: number, octave: number) => ROOT * 2 ** (SCALE[who]! / 12 + octave);

export function createSound() {
  let context: AudioContext | undefined;
  let out: GainNode | undefined;
  let next = 0;
  let on = true;

  /** Strikes a note `after` seconds from now. */
  const strike = (pitch: number, loud: number, after = 0) => {
    if (!context || !out || !on || context.state !== 'running') return;
    const at = Math.max(context.currentTime + after, next);
    // A drag that outruns the notes drops them
    if (at > context.currentTime + after + 0.25) return;
    next = at + GAP;
    // A bar's two loudest partials
    for (const [ratio, share, ring] of [
      [1, 1, 0.55],
      [3.93, 0.22, 0.12],
    ] as const) {
      const tone = context.createOscillator();
      const level = context.createGain();
      tone.frequency.value = pitch * ratio;
      level.gain.setValueAtTime(0, at);
      level.gain.linearRampToValueAtTime(loud * share, at + 0.006);
      level.gain.exponentialRampToValueAtTime(1e-4, at + ring);
      tone.connect(level).connect(out);
      tone.start(at);
      tone.stop(at + ring + 0.02);
    }
  };

  return {
    /** Starts on the first touch, as browsers ask, where there is audio at all. */
    start() {
      if (!on || typeof AudioContext === 'undefined') return;
      if (!context) {
        context = new AudioContext();
        const limiter = context.createDynamicsCompressor();
        limiter.threshold.value = -14;
        limiter.ratio.value = 12;
        out = context.createGain();
        out.gain.value = 0.5;
        out.connect(limiter).connect(context.destination);
      }
      if (context.state === 'suspended') void context.resume();
    },
    set on(value: boolean) {
      on = value;
    },
    /** A colleague can join, or no longer can. */
    turn(who: number, joins: boolean) {
      strike(pitchOf(who, joins ? 1 : 0), joins ? 0.22 : 0.3);
    },
    /** Everyone is happy. */
    chord() {
      next = 0;
      [0, 2, 3, 5, 7].forEach((who, i) => strike(pitchOf(who, 1), 0.24, i * 0.07));
    },
    destroy() {
      void context?.close();
      context = undefined;
    },
  };
}
