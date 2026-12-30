/** Small synthesised sounds, silent until a touch starts them and where there is no Web Audio. */
export function createAudio(options: { on: () => boolean }) {
  let context: AudioContext | undefined;
  let out: AudioNode | undefined;
  let last = 0;

  const tone = (from: number, to: number, seconds: number, level: number, type: OscillatorType) => {
    if (!context || !out || !options.on()) return;
    const at = context.currentTime;
    const source = context.createOscillator();
    const gain = context.createGain();
    source.type = type;
    source.frequency.setValueAtTime(from, at);
    source.frequency.exponentialRampToValueAtTime(to, at + seconds);
    gain.gain.setValueAtTime(0.0001, at);
    gain.gain.exponentialRampToValueAtTime(level, at + 0.008);
    gain.gain.exponentialRampToValueAtTime(0.0001, at + seconds);
    source.connect(gain).connect(out);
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
      limiter.threshold.value = -14;
      limiter.connect(context.destination);
      out = limiter;
    },

    /** A file squeaks into place, higher the fuller the case is. */
    pop(share: number) {
      const now = context?.currentTime ?? 0;
      if (now - last < 0.05) return;
      last = now;
      const pitch = 260 + 640 * share ** 6 + Math.random() * 90;
      tone(pitch, pitch * 1.7, 0.09, 0.09, 'sine');
    },

    /** A bell for the last gap. */
    done() {
      tone(880, 878, 0.5, 0.12, 'sine');
      tone(1320, 1318, 0.7, 0.07, 'sine');
    },

    creak(strain: number) {
      tone(90 + strain * 130, 70 + strain * 170, 0.12, 0.06, 'triangle');
    },

    burst() {
      tone(190, 38, 0.6, 0.5, 'sine');
      tone(700, 120, 0.22, 0.16, 'triangle');
    },

    destroy() {
      void context?.close();
      context = undefined;
    },
  };
}
