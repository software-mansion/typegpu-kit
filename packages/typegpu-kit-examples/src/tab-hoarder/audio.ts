/** A music-box tune, louder the nearer its page is. Silent until a touch, and without Web Audio. */
export function createAudio(options: { on: () => boolean }) {
  let context: AudioContext | undefined;
  let room: GainNode | undefined;
  let pan: StereoPannerNode | undefined;
  let out: AudioNode | undefined;
  let next = 0;
  let beat = 0;

  /** Semitones above A3 per half beat; null rests. */
  const TUNE = [0, 7, 12, null, 16, 12, 7, null, 5, 9, 12, null, 17, 12, 14, 12];
  const HALF_BEAT = 60 / 112 / 2;

  const pluck = (hertz: number, at: number, level: number, into: AudioNode, seconds = 0.5) => {
    if (!context) return;
    const source = context.createOscillator();
    const gain = context.createGain();
    source.type = 'triangle';
    source.frequency.value = hertz;
    gain.gain.setValueAtTime(0.0001, at);
    gain.gain.exponentialRampToValueAtTime(level, at + 0.01);
    gain.gain.exponentialRampToValueAtTime(0.0001, at + seconds);
    source.connect(gain).connect(into);
    source.start(at);
    source.stop(at + seconds + 0.02);
  };

  return {
    /** Starts sound. Browsers allow it only from a press or a drag. */
    wake() {
      if (context?.state === 'suspended') void context.resume();
      if (context || typeof AudioContext === 'undefined' || !options.on()) return;
      context = new AudioContext();
      const limiter = context.createDynamicsCompressor();
      limiter.threshold.value = -16;
      limiter.connect(context.destination);
      room = context.createGain();
      room.gain.value = 0;
      pan = context.createStereoPanner();
      room.connect(pan).connect(limiter);
      out = limiter;
    },

    /** Schedules the notes due soon, at the loudness of a page `distance` away to the `side`. */
    play(distance: number, side: number, playing: boolean) {
      if (!context || !room || !pan) return;
      const now = context.currentTime;
      const level = playing && options.on() ? Math.exp(-distance * 0.55) : 0;
      room.gain.setTargetAtTime(level, now, 0.06);
      pan.pan.setTargetAtTime(Math.max(-0.8, Math.min(0.8, side)), now, 0.06);
      if (next < now) next = now + 0.05;
      while (next < now + 0.15) {
        const note = TUNE[beat % TUNE.length];
        if (note != null) pluck(220 * 2 ** (note / 12), next, 0.2, room);
        if (beat % 4 === 0) pluck(110, next, 0.16, room, 0.35);
        next += HALF_BEAT;
        beat++;
      }
    },

    /** A tab closes, or a new one pops open. */
    pop(open: boolean) {
      if (!context || !out || !options.on()) return;
      pluck(open ? 660 : 180, context.currentTime, 0.18, out, open ? 0.18 : 0.12);
    },

    destroy() {
      void context?.close();
      context = undefined;
    },
  };
}
