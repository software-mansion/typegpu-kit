/** Small wet sounds for the dots, made on the spot. Silent where there is no `AudioContext`. */
export function createSounds(enabled: () => boolean) {
  let context: AudioContext | undefined;
  let out: AudioNode | undefined;

  /** The mixer, once a touch has woken it; browsers refuse sound before one. */
  const mixer = () => (enabled() && context?.state === 'running' ? out : undefined);

  const wake = () => {
    if (!enabled() || typeof AudioContext === 'undefined') return;
    if (!context) {
      context = new AudioContext();
      const limiter = context.createDynamicsCompressor();
      const gain = context.createGain();
      gain.gain.value = 0.4;
      gain.connect(limiter).connect(context.destination);
      out = gain;
    }
    if (context.state === 'suspended') void context.resume();
  };

  /** One drop: a sine that rises from `low` to `high` hertz and dies away. */
  const drop = (delay: number, low: number, high: number, length: number, loud: number) => {
    const to = mixer();
    if (!context || !to) return;
    const start = context.currentTime + delay;
    const voice = context.createOscillator();
    const gain = context.createGain();
    voice.frequency.setValueAtTime(low, start);
    voice.frequency.exponentialRampToValueAtTime(high, start + length);
    gain.gain.setValueAtTime(0, start);
    gain.gain.linearRampToValueAtTime(loud, start + 0.006);
    gain.gain.exponentialRampToValueAtTime(1e-4, start + length);
    voice.connect(gain).connect(to);
    voice.start(start);
    voice.stop(start + length + 0.02);
  };

  /** Many drops over `length` seconds, thinning out. */
  const spill = (count: number, length: number, low: number, high: number) => {
    for (let i = 0; i < count; i++) {
      const pitch = low * (high / low) ** Math.random();
      drop(length * Math.random() ** 1.7, pitch, pitch * 1.8, 0.05 + Math.random() * 0.06, 0.1);
    }
  };

  return {
    wake,
    tap: () => drop(0, 420, 700, 0.09, 0.25),
    burst() {
      drop(0, 150, 60, 0.22, 0.6);
      spill(46, 0.9, 380, 1500);
    },
    call: () => spill(30, 1.3, 900, 420),
    wave: () => drop(0, 320, 90, 1.4, 0.35),
    divide: (grown: number) => drop(0, 300 + grown * 620, 520 + grown * 900, 0.1, 0.25),
    destroy() {
      void context?.close();
      context = undefined;
    },
  };
}
export type Sounds = ReturnType<typeof createSounds>;
