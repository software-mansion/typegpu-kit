// A soft pop when a slice lifts and a snap when its cheese gives way, made from noise and a sine

export function createAudio() {
  let context: AudioContext | undefined;
  let out: AudioNode | undefined;
  let enabled = true;

  /** Starts the sound at the first touch, as browsers require. Does nothing without Web Audio. */
  const wake = () => {
    if (context || !enabled || typeof AudioContext === 'undefined') return;
    context = new AudioContext();
    const limiter = context.createDynamicsCompressor();
    limiter.threshold.value = -12;
    limiter.ratio.value = 16;
    const volume = context.createGain();
    volume.gain.value = 0.5;
    volume.connect(limiter).connect(context.destination);
    out = volume;
  };

  const tone = (from: number, to: number, seconds: number, loud: number, wait = 0) => {
    if (!context || !out || !enabled) return;
    const start = context.currentTime + wait;
    const voice = context.createOscillator();
    const gain = context.createGain();
    voice.frequency.setValueAtTime(from, start);
    voice.frequency.exponentialRampToValueAtTime(to, start + seconds);
    gain.gain.setValueAtTime(0, start);
    gain.gain.linearRampToValueAtTime(loud, start + 0.008);
    gain.gain.exponentialRampToValueAtTime(0.001, start + seconds);
    voice.connect(gain).connect(out);
    voice.start(start);
    voice.stop(start + seconds + 0.02);
  };

  return {
    wake,
    set(on: boolean) {
      enabled = on;
    },
    lift() {
      tone(150, 420, 0.16, 0.5);
      tone(300, 640, 0.12, 0.16, 0.03);
    },
    snap() {
      tone(900, 240, 0.09, 0.3);
      tone(620, 180, 0.12, 0.22, 0.05);
    },
    destroy() {
      void context?.close();
      context = undefined;
    },
  };
}
