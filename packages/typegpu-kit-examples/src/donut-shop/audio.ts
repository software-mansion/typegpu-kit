// The kitchen's sounds, made from noise and a few tones once a hand has touched the page

export type Sound = 'sprinkle' | 'land' | 'bite' | 'shut' | 'ding';

const RATE_OF_LANDING = 0.035;

/** Does nothing where there is no Web Audio, as in tests and on native. */
export function createKitchen() {
  let context: AudioContext | undefined;
  let out: GainNode | undefined;
  let noise: AudioBuffer | undefined;
  let stream: GainNode | undefined;
  let flowing = 0;
  let lastLanding = 0;
  let on = true;

  const start = () => {
    if (typeof AudioContext === 'undefined' || !on) return;
    if (context) {
      if (context.state === 'suspended') void context.resume();
      return;
    }
    context = new AudioContext();
    out = context.createGain();
    out.gain.value = 0.5;
    const limiter = context.createDynamicsCompressor();
    limiter.threshold.value = -14;
    limiter.ratio.value = 12;
    out.connect(limiter).connect(context.destination);
    noise = context.createBuffer(1, context.sampleRate, context.sampleRate);
    const grain = noise.getChannelData(0);
    for (let i = 0; i < grain.length; i++) grain[i] = Math.random() * 2 - 1;

    // Icing: low noise that wobbles, silent until something pours
    const flow = context.createBufferSource();
    flow.buffer = noise;
    flow.loop = true;
    const thick = context.createBiquadFilter();
    thick.type = 'lowpass';
    thick.frequency.value = 420;
    thick.Q.value = 6;
    const wobble = context.createOscillator();
    wobble.frequency.value = 7;
    const depth = context.createGain();
    depth.gain.value = 190;
    wobble.connect(depth).connect(thick.frequency);
    stream = context.createGain();
    stream.gain.value = 0;
    flow.connect(thick).connect(stream).connect(out);
    flow.start();
    wobble.start();
  };

  /** A burst of noise through a band at `pitch`. */
  const puff = (pitch: number, after: number, length: number, level: number) => {
    if (!context || !out || !noise) return;
    const at = context.currentTime + after;
    const source = context.createBufferSource();
    const band = context.createBiquadFilter();
    const loud = context.createGain();
    source.buffer = noise;
    band.type = 'bandpass';
    band.frequency.value = pitch;
    band.Q.value = 1.4;
    loud.gain.setValueAtTime(0, at);
    loud.gain.linearRampToValueAtTime(level, at + 0.004);
    loud.gain.setTargetAtTime(0, at + 0.004, length / 3);
    source.connect(band).connect(loud).connect(out);
    source.start(at, Math.random() * 0.5, length * 2);
  };

  const tone = (from: number, to: number, after: number, length: number, level: number) => {
    if (!context || !out) return;
    const at = context.currentTime + after;
    const source = context.createOscillator();
    const loud = context.createGain();
    source.frequency.setValueAtTime(from, at);
    source.frequency.exponentialRampToValueAtTime(to, at + length * 0.6);
    loud.gain.setValueAtTime(0, at);
    loud.gain.linearRampToValueAtTime(level, at + 0.006);
    loud.gain.setTargetAtTime(0, at + 0.006, length / 3);
    source.connect(loud).connect(out);
    source.start(at);
    source.stop(at + length * 2);
  };

  const play: Record<Sound, () => void> = {
    sprinkle: () => puff(5200, 0, 0.5, 0.16),
    land() {
      // Many land at once; a few are heard
      if (!context || context.currentTime - lastLanding < RATE_OF_LANDING) return;
      lastLanding = context.currentTime;
      const pitch = 1500 + Math.random() * 1900;
      tone(pitch, pitch * 0.9, 0, 0.05, 0.06);
    },
    bite() {
      tone(150, 62, 0, 0.16, 0.5);
      for (let k = 0; k < 6; k++)
        puff(900 + Math.random() * 2600, k * 0.022 + Math.random() * 0.012, 0.06, 0.5);
    },
    shut() {
      tone(110, 48, 0, 0.22, 0.6);
      puff(420, 0, 0.14, 0.5);
    },
    ding() {
      tone(1318, 1318, 0, 0.7, 0.16);
      tone(1760, 1760, 0.11, 0.9, 0.14);
    },
  };

  return {
    /** Wakes the sound, from a gesture. */
    start,
    play(sound: Sound) {
      if (on && context) play[sound]();
    },
    /** How hard icing pours, from 0 to 1. */
    pour(amount: number) {
      const wanted = on ? amount * 0.34 : 0;
      if (!context || !stream || wanted === flowing) return;
      flowing = wanted;
      stream.gain.setTargetAtTime(wanted, context.currentTime, 0.05);
    },
    set on(value: boolean) {
      on = value;
    },
    destroy() {
      void context?.close();
      context = undefined;
    },
  };
}
