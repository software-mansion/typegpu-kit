// The app's sounds, made on the spot: a note as a room is done and a chirp as the robot sets off

/** A pentatonic scale, in semitones above the first note. */
const SCALE = [0, 2, 4, 7, 9, 12, 14, 16];

export function createAudio() {
  let context: AudioContext | undefined;
  let out: AudioNode | undefined;
  let notes = 0;

  const ping = (semitones: number, delay: number, loud: number, length: number) => {
    if (!context || !out) return;
    const start = context.currentTime + delay;
    const tone = context.createOscillator();
    const level = context.createGain();
    tone.type = 'sine';
    tone.frequency.value = 523.25 * 2 ** (semitones / 12);
    level.gain.setValueAtTime(0, start);
    level.gain.linearRampToValueAtTime(loud, start + 0.012);
    level.gain.exponentialRampToValueAtTime(0.0001, start + length);
    tone.connect(level).connect(out);
    tone.start(start);
    tone.stop(start + length);
  };

  return {
    on: true,
    /** Makes the sound at the first touch, as browsers ask. Does nothing without Web Audio. */
    wake() {
      if (context || typeof AudioContext === 'undefined') return;
      context = new AudioContext();
      const limiter = context.createDynamicsCompressor();
      limiter.connect(context.destination);
      out = limiter;
    },
    done() {
      if (!this.on) return;
      const note = SCALE[notes++ % SCALE.length]!;
      ping(note, 0, 0.12, 0.7);
      ping(note + 7, 0.09, 0.08, 0.9);
    },
    sent() {
      if (!this.on) return;
      ping(7, 0, 0.08, 0.16);
      ping(12, 0.08, 0.08, 0.22);
    },
    destroy() {
      void context?.close();
    },
  };
}
