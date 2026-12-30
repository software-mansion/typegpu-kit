/** Seconds of noise that every sound is cut from. */
const NOISE = 2;
/** Most canopies heard opening within `CROWD` seconds. */
const VOICES = 7;
const CROWD = 0.5;
const LOUD = 0.55;

export type Audio = ReturnType<typeof createAudio>;

/**
 * The sounds of the desktop, made as they play: wind, nylon that snaps open, and files that land.
 * Silent until `wake`, which a browser allows only during a press.
 */
export function createAudio() {
  let context: AudioContext | undefined;
  let out: GainNode | undefined;
  let noise: AudioBuffer | undefined;
  let wind: { gain: GainNode; filter: BiquadFilterNode } | undefined;
  let on = true;
  let recent: number[] = [];

  /** A burst of noise through a band that slides from one pitch to another. */
  const burst = ({
    from,
    to,
    q,
    peak,
    attack,
    decay,
    pan = 0,
    wait = 0,
  }: {
    from: number;
    to: number;
    q: number;
    peak: number;
    attack: number;
    decay: number;
    pan?: number;
    wait?: number;
  }) => {
    if (!on || !context || !out || !noise) return;
    const at = context.currentTime + wait;
    const end = at + attack + decay;
    const source = new AudioBufferSourceNode(context, { buffer: noise });
    const filter = new BiquadFilterNode(context, { type: 'bandpass', Q: q });
    filter.frequency.setValueAtTime(from, at);
    filter.frequency.exponentialRampToValueAtTime(to, end);
    const gain = new GainNode(context, { gain: 0 });
    gain.gain.setValueAtTime(0, at);
    gain.gain.linearRampToValueAtTime(peak, at + attack);
    gain.gain.setTargetAtTime(0, at + attack, decay / 4);
    source
      .connect(filter)
      .connect(gain)
      .connect(new StereoPannerNode(context, { pan: Math.min(Math.max(pan, -0.9), 0.9) }))
      .connect(out);
    source.start(at, Math.random() * (NOISE / 2));
    source.stop(end + 0.1);
  };

  /** A tone that falls from one pitch to another and dies away. */
  const tone = (
    from: number,
    to: number,
    peak: number,
    decay: number,
    wait = 0,
    type: OscillatorType = 'sine',
  ) => {
    if (!on || !context || !out) return;
    const at = context.currentTime + wait;
    const source = new OscillatorNode(context, { type });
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

  return {
    /** Starts the sound; call it while a press or a stroke is handled. */
    wake() {
      if (!on || typeof AudioContext === 'undefined') return;
      // Only a press may start it, and a stroke may come first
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
      const source = new AudioBufferSourceNode(context, { buffer: noise, loop: true });
      const filter = new BiquadFilterNode(context, { type: 'bandpass', frequency: 320, Q: 0.7 });
      const gain = new GainNode(context, { gain: 0 });
      source.connect(filter).connect(gain).connect(out);
      source.start();
      wind = { gain, filter };
    },
    /** Turns the sound on or off. */
    set on(value: boolean) {
      if (value === on) return;
      on = value;
      if (context && out) out.gain.setTargetAtTime(on ? LOUD : 0, context.currentTime, 0.04);
    },
    /** How hard the air blows, 0 to 1. */
    blow(strength: number) {
      if (!on || !context || !wind) return;
      const at = context.currentTime;
      wind.gain.gain.setTargetAtTime(0.025 + strength * 0.4, at, 0.12);
      wind.filter.frequency.setTargetAtTime(280 + strength * 900, at, 0.15);
    },
    /** A canopy that snaps open: a crack of nylon over a thud of air. */
    snap(pan: number, strength: number) {
      if (!on || !context) return;
      const now = context.currentTime;
      recent = recent.filter((at) => now - at < CROWD);
      if (recent.length >= VOICES) return;
      const soft = 1 / Math.sqrt(1 + recent.length * 1.6);
      recent.push(now);
      const pitch = 0.85 + Math.random() * 0.35;
      burst({
        from: 1500 * pitch,
        to: 420,
        q: 0.8,
        peak: 1.1 * soft * (0.4 + strength * 0.6),
        attack: 0.005,
        decay: 0.2,
        pan,
      });
      burst({
        from: 500 * pitch,
        to: 180,
        q: 0.6,
        peak: 0.7 * soft,
        attack: 0.02,
        decay: 0.4,
        pan,
        wait: 0.03,
      });
      tone(120 * pitch, 58, 0.6 * soft, 0.22);
    },
    /** A file pulled out of its place, or let go over it. */
    rustle(peak = 0.35) {
      burst({ from: 2600, to: 4200, q: 0.9, peak, attack: 0.02, decay: 0.09 });
    },
    click() {
      tone(1500, 900, 0.12, 0.035, 0, 'triangle');
    },
    /** Files called back up to their places. */
    recall() {
      burst({ from: 300, to: 2400, q: 1.4, peak: 0.6, attack: 0.35, decay: 0.35 });
    },
    /** A file on the grass, or into the bin, which rings. */
    land(pan: number, weight: number, strength: number, inBin: boolean) {
      const hard = Math.min(weight * (0.25 + strength), 4);
      burst({
        from: 420,
        to: 130,
        q: 0.7,
        peak: 0.12 + hard * 0.3,
        attack: 0.006,
        decay: 0.14 + hard * 0.08,
        pan,
      });
      if (hard > 1.4) tone(74, 31, 1.1, 0.7);
      if (inBin)
        for (const [k, pitch] of [311, 498, 743, 1012].entries())
          tone(pitch, pitch * 0.995, 0.16 / (k + 1), 0.9 - k * 0.15);
    },
    /** Frees the sound; `Scope` calls it with the rest of the scene. */
    destroy() {
      void context?.close();
      context = undefined;
      wind = undefined;
    },
  };
}
