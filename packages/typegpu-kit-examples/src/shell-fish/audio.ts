// Small wet sounds: a knuckle on the glass, keys, bubbles and a gulp. Silent until the first touch,
// and where there is no Web Audio

export type Audio = ReturnType<typeof createAudio>;

export function createAudio() {
  let context: AudioContext | undefined;
  let out: GainNode | undefined;
  let last = -1;

  const tone = (
    from: number,
    to: number,
    length: number,
    options: { gain: number; after?: number; type?: OscillatorType },
  ) => {
    if (!context || !out) return;
    const start = context.currentTime + (options.after ?? 0);
    const voice = context.createOscillator();
    const level = context.createGain();
    voice.type = options.type ?? 'sine';
    voice.frequency.setValueAtTime(from, start);
    voice.frequency.exponentialRampToValueAtTime(to, start + length);
    level.gain.setValueAtTime(0.0001, start);
    level.gain.exponentialRampToValueAtTime(options.gain, start + 0.006);
    level.gain.exponentialRampToValueAtTime(0.0001, start + length);
    voice.connect(level).connect(out);
    voice.start(start);
    voice.stop(start + length + 0.02);
  };

  const bubble = (after = 0, pitch = 1) =>
    tone(420 * pitch, 980 * pitch, 0.09, { gain: 0.05, after });

  return {
    on: true,
    /** Opens the sound, from a touch. */
    wake() {
      if (!this.on || context || typeof AudioContext === 'undefined') return;
      context = new AudioContext();
      const limit = context.createDynamicsCompressor();
      limit.threshold.value = -14;
      limit.ratio.value = 12;
      out = context.createGain();
      out.gain.value = 0.7;
      out.connect(limit).connect(context.destination);
    },
    turn(on: boolean) {
      this.on = on;
      if (out) out.gain.value = on ? 0.7 : 0;
    },
    tap() {
      tone(210, 62, 0.16, { gain: 0.5 });
      tone(1300, 500, 0.035, { gain: 0.09, type: 'triangle' });
      bubble(0.09, 0.8);
    },
    key() {
      if (!context || context.currentTime - last < 0.03) return;
      last = context.currentTime;
      tone(1500 + ((last * 977) % 500), 700, 0.022, { gain: 0.035, type: 'triangle' });
    },
    bubble,
    gulp() {
      tone(260, 70, 0.17, { gain: 0.42 });
      tone(120, 330, 0.12, { gain: 0.25, after: 0.13 });
      for (let i = 0; i < 4; i++) bubble(0.45 + i * 0.08, 0.7 + i * 0.16);
    },
    destroy() {
      void context?.close();
      context = undefined;
    },
  };
}
