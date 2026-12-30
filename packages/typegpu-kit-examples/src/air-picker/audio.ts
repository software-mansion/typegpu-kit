// A few soft notes: a bead leaving, a bead landing, and the green

/** A pentatonic scale from the dark swatches up, in hertz. */
const NOTES = [392, 440, 523.25, 587.33, 659.25];
const GREEN = [587.33, 880, 1174.66, 1760];

/** Plays nothing until `wake`, which a press or drag calls, or where there is no `AudioContext`. */
export function createAudio(sounding: () => boolean) {
  let context: AudioContext | undefined;
  let out: AudioNode | undefined;

  const note = (hertz: number, loud: number, after: number, lasts: number, bend = 1) => {
    if (!context || !out || !sounding()) return;
    const start = context.currentTime + after;
    const tone = context.createOscillator();
    const level = context.createGain();
    tone.frequency.setValueAtTime(hertz, start);
    if (bend !== 1) tone.frequency.exponentialRampToValueAtTime(hertz * bend, start + lasts * 0.3);
    level.gain.setValueAtTime(0, start);
    level.gain.linearRampToValueAtTime(loud, start + 0.012);
    level.gain.exponentialRampToValueAtTime(1e-4, start + lasts);
    tone.connect(level).connect(out);
    tone.start(start);
    tone.stop(start + lasts + 0.05);
  };

  return {
    wake() {
      if (context?.state === 'suspended') void context.resume();
      if (context || typeof AudioContext === 'undefined') return;
      context = new AudioContext();
      const limiter = context.createDynamicsCompressor();
      limiter.threshold.value = -14;
      limiter.connect(context.destination);
      out = limiter;
    },
    /** A drop leaves: a short note that bends up. */
    leave() {
      note(330, 0.07, 0, 0.16, 1.7);
    },
    /** A drop lands in a swatch, or as the full stop. */
    land(slot: number) {
      if (slot < 0) GREEN.forEach((hertz, i) => note(hertz, 0.08 / (i + 1), i * 0.07, 1.9));
      else {
        note(NOTES[slot % NOTES.length]!, 0.13, 0, 0.7);
        note(NOTES[slot % NOTES.length]! * 2, 0.035, 0.01, 0.4);
      }
    },
    destroy() {
      void context?.close();
      context = undefined;
      out = undefined;
    },
  };
}
