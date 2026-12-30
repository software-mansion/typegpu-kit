/** Seconds of noise that every sound is cut from. */
const NOISE = 2;
const LOUD = 0.5;

/**
 * The sounds of the page, made as they play: the wind of its speed, which thins out with the air
 * until space is silent, clicks, the burning fall and the splash. Silent until `wake`, which a
 * browser allows only during a press.
 */
export function createAudio() {
  let context: AudioContext | undefined;
  let out: GainNode | undefined;
  let noise: AudioBuffer | undefined;
  let wind: { gain: GainNode; filter: BiquadFilterNode } | undefined;
  let fire: GainNode | undefined;
  let on = true;

  const burst = (
    from: number,
    to: number,
    peak: number,
    attack: number,
    decay: number,
    wait = 0,
  ) => {
    if (!on || !context || !out || !noise) return;
    const at = context.currentTime + wait;
    const end = at + attack + decay;
    const source = new AudioBufferSourceNode(context, { buffer: noise });
    const filter = new BiquadFilterNode(context, { type: 'bandpass', Q: 0.8 });
    filter.frequency.setValueAtTime(from, at);
    filter.frequency.exponentialRampToValueAtTime(to, end);
    const gain = new GainNode(context, { gain: 0 });
    gain.gain.setValueAtTime(0, at);
    gain.gain.linearRampToValueAtTime(peak, at + attack);
    gain.gain.setTargetAtTime(0, at + attack, decay / 4);
    source.connect(filter).connect(gain).connect(out);
    source.start(at, Math.random() * (NOISE / 2));
    source.stop(end + 0.1);
  };
  const tone = (from: number, to: number, peak: number, decay: number, wait = 0) => {
    if (!on || !context || !out) return;
    const at = context.currentTime + wait;
    const source = new OscillatorNode(context, { type: 'sine' });
    source.frequency.setValueAtTime(from, at);
    source.frequency.exponentialRampToValueAtTime(to, at + decay);
    const gain = new GainNode(context, { gain: 0 });
    gain.gain.setValueAtTime(0, at);
    gain.gain.linearRampToValueAtTime(peak, at + 0.006);
    gain.gain.setTargetAtTime(0, at + 0.006, decay / 4);
    source.connect(gain).connect(out);
    source.start(at);
    source.stop(at + decay * 1.5);
  };
  const steady = (type: BiquadFilterType, frequency: number) => {
    const gain = new GainNode(context!, { gain: 0 });
    const filter = new BiquadFilterNode(context!, { type, frequency, Q: 0.6 });
    const source = new AudioBufferSourceNode(context!, { buffer: noise!, loop: true });
    source.connect(filter).connect(gain).connect(out!);
    source.start();
    return { gain, filter };
  };

  return {
    /** Starts the sound; call it while a press or a stroke is handled. */
    wake() {
      if (!on || typeof AudioContext === 'undefined') return;
      if (context?.state === 'suspended') void context.resume();
      if (context) return;
      context = new AudioContext();
      void context.resume();
      const limiter = new DynamicsCompressorNode(context, {
        threshold: -14,
        knee: 8,
        ratio: 12,
        attack: 0.002,
        release: 0.18,
      });
      out = new GainNode(context, { gain: LOUD });
      out.connect(limiter).connect(context.destination);
      noise = new AudioBuffer({
        length: context.sampleRate * NOISE,
        sampleRate: context.sampleRate,
      });
      const samples = noise.getChannelData(0);
      for (let i = 0; i < samples.length; i++) samples[i] = Math.random() * 2 - 1;
      wind = steady('bandpass', 400);
      fire = steady('lowpass', 210).gain;
    },
    set on(value: boolean) {
      if (value === on) return;
      on = value;
      if (context && out) out.gain.setTargetAtTime(on ? LOUD : 0, context.currentTime, 0.04);
    },
    /** The rush of air at `speed` screens a second, where `air` of its density is left. */
    rush(speed: number, air: number, heat: number) {
      if (!on || !context || !wind || !fire) return;
      const at = context.currentTime;
      const fast = Math.min(Math.abs(speed) / 6, 1);
      wind.gain.gain.setTargetAtTime((0.015 + fast * 0.5) * air, at, 0.1);
      wind.filter.frequency.setTargetAtTime(260 + fast * 1500, at, 0.1);
      fire.gain.setTargetAtTime(heat * 0.9, at, 0.12);
    },
    click() {
      tone(1300, 700, 0.18, 0.05);
      burst(2400, 1500, 0.1, 0.002, 0.03);
    },
    /** The bite that lets gravity in. */
    crunch() {
      for (const wait of [0, 0.05, 0.09]) burst(1700, 700, 0.5, 0.003, 0.05, wait);
    },
    splash() {
      burst(420, 1500, 1, 0.01, 0.5);
      burst(900, 260, 0.7, 0.03, 0.9, 0.08);
      // A hot cookie hisses as it goes under
      burst(7000, 3200, 0.45, 0.02, 1.3, 0.06);
      tone(150, 48, 0.8, 0.35);
      for (const [k, pitch] of [620, 840, 510, 990].entries())
        tone(pitch, pitch * 1.7, 0.13, 0.09, 0.35 + k * 0.11);
    },
    bump(speed: number) {
      tone(130, 45, Math.min(speed * 0.2, 0.8), 0.2);
    },
    /** Frees the sound; `Scope` calls it with the rest of the scene. */
    destroy() {
      void context?.close();
      context = undefined;
      wind = undefined;
    },
  };
}
