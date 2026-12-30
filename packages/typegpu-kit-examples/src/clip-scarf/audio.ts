// Sound, all of it synthesised: silk rushing through the slot, a cork-like pop per knot, and a
// slide back up when everything is undone. Made on the first touch, and silent without Web Audio

export interface Sounds {
  /** Starts the context, inside a press or a drag. */
  wake(): void;
  /**
   * Follows the rope's speed in world units a second, pops for each new knot, and plays a fanfare
   * when `tada` says what came out should not have.
   */
  follow(speed: number, knots: number, tada: boolean, volume: number): void;
  destroy(): void;
}

/** Notes the pops climb through, in hertz: a pentatonic scale. */
const NOTES = [262, 294, 330, 392, 440, 523, 587, 659, 784, 880];
/** World units a second at which the silk is loudest. */
const LOUD = 40;

export function createSounds(): Sounds {
  let context: AudioContext | undefined;
  let rush: { gain: GainNode; filter: BiquadFilterNode } | undefined;
  let out: GainNode | undefined;
  let last = 0;

  const wake = () => {
    if (typeof AudioContext === 'undefined') return;
    if (context) {
      if (context.state === 'suspended') void context.resume();
      return;
    }
    context = new AudioContext();
    const limiter = context.createDynamicsCompressor();
    limiter.threshold.value = -14;
    limiter.ratio.value = 12;
    out = context.createGain();
    out.gain.value = 0;
    out.connect(limiter).connect(context.destination);

    // Two seconds of noise, looped through a filter that opens with speed
    const noise = context.createBuffer(1, context.sampleRate * 2, context.sampleRate);
    const samples = noise.getChannelData(0);
    for (let i = 0; i < samples.length; i++) samples[i] = Math.random() * 2 - 1;
    const source = context.createBufferSource();
    source.buffer = noise;
    source.loop = true;
    const filter = context.createBiquadFilter();
    filter.type = 'bandpass';
    filter.Q.value = 0.6;
    const gain = context.createGain();
    gain.gain.value = 0;
    source.connect(filter).connect(gain).connect(out);
    source.start();
    rush = { gain, filter };
  };

  const pop = (at: number, up: boolean) => {
    if (!context || !out) return;
    const now = context.currentTime;
    const pitch = NOTES[at % NOTES.length]!;
    const tone = context.createOscillator();
    const gain = context.createGain();
    tone.frequency.setValueAtTime(pitch * (up ? 0.6 : 1.3), now);
    tone.frequency.exponentialRampToValueAtTime(pitch, now + 0.05);
    gain.gain.setValueAtTime(0, now);
    gain.gain.linearRampToValueAtTime(0.22, now + 0.006);
    gain.gain.exponentialRampToValueAtTime(0.0008, now + 0.2);
    tone.connect(gain).connect(out);
    tone.start(now);
    tone.stop(now + 0.22);
  };

  /** Ta, and a longer da, on a small brass section. */
  const fanfare = () => {
    if (!context || !out) return;
    const now = context.currentTime;
    for (const [at, length] of [
      [0.02, 0.11],
      [0.17, 0.75],
    ] as const) {
      for (const pitch of [349, 440, 523, 698]) {
        const tone = context.createOscillator();
        const filter = context.createBiquadFilter();
        const gain = context.createGain();
        tone.type = 'sawtooth';
        tone.frequency.value = pitch;
        filter.type = 'lowpass';
        filter.frequency.setValueAtTime(500, now + at);
        filter.frequency.linearRampToValueAtTime(2600, now + at + 0.05);
        gain.gain.setValueAtTime(0, now + at);
        gain.gain.linearRampToValueAtTime(0.075, now + at + 0.02);
        gain.gain.setValueAtTime(0.075, now + at + length * 0.6);
        gain.gain.linearRampToValueAtTime(0, now + at + length);
        tone.connect(filter).connect(gain).connect(out);
        tone.start(now + at);
        tone.stop(now + at + length);
      }
    }
  };

  return {
    wake,
    follow(speed, knots, tada, volume) {
      const before = last;
      last = knots;
      if (!context || !rush || !out) return;
      const now = context.currentTime;
      const share = Math.min(1, Math.abs(speed) / LOUD);
      out.gain.setTargetAtTime(volume, now, 0.03);
      rush.gain.gain.setTargetAtTime(share ** 1.4 * 0.3, now, 0.05);
      rush.filter.frequency.setTargetAtTime(700 + share * 3600, now, 0.05);
      if (knots > before && tada) fanfare();
      else if (knots !== before) pop(knots, knots > before);
    },
    destroy() {
      void context?.close();
      context = undefined;
      rush = undefined;
      out = undefined;
    },
  };
}
