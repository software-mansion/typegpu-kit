// The cabin's sounds, made on the spot: air and engines behind a wall, a shade on its rails,
// and the chime. Nothing here runs until somebody touches the cabin.

/** Loudest the cabin gets, and how loud its hum is in it. */
const LOUD = 0.5;
const HUM = 0.11;
/** The chime's two notes, a third apart as cabins have it, and what each kind of news plays. */
const HIGH = 622.25;
const LOW = 493.88;

export type Sounds = ReturnType<typeof createSounds>;

export function createSounds() {
  let context: AudioContext | undefined;
  let master: GainNode | undefined;
  let rush: GainNode | undefined;
  let rail: GainNode | undefined;
  let noise: AudioBuffer | undefined;
  let on = true;

  const open = () => {
    // Phones count a lifted finger as a gesture, not one that lands, so it may take two calls
    if (context?.state === 'suspended') void context.resume();
    if (context || typeof AudioContext === 'undefined') return;
    context = new AudioContext();
    const limiter = new DynamicsCompressorNode(context, {
      threshold: -14,
      ratio: 12,
      release: 0.2,
    });
    master = new GainNode(context, { gain: 0 });
    master.connect(limiter).connect(context.destination);

    noise = context.createBuffer(1, context.sampleRate * 3, context.sampleRate);
    const samples = noise.getChannelData(0);
    // Brown noise, leaning on what came before, as air outside a hull does
    let last = 0;
    for (let i = 0; i < samples.length; i++) {
      last = (last + 0.04 * (Math.random() * 2 - 1)) / 1.02;
      samples[i] = last * 6;
    }
    const air = new AudioBufferSourceNode(context, { buffer: noise, loop: true });
    const wall = new BiquadFilterNode(context, { type: 'lowpass', frequency: 420, Q: 0.4 });
    rush = new GainNode(context, { gain: HUM });
    air.connect(wall).connect(rush).connect(master);
    air.start();

    const scrape = new AudioBufferSourceNode(context, {
      buffer: noise,
      loop: true,
      playbackRate: 2.4,
    });
    const plastic = new BiquadFilterNode(context, { type: 'bandpass', frequency: 1500, Q: 0.8 });
    rail = new GainNode(context, { gain: 0 });
    scrape.connect(plastic).connect(rail).connect(master);
    scrape.start();
  };

  /** A struck, dying tone. */
  const strike = (
    frequency: number,
    at: number,
    loud: number,
    length: number,
    type: OscillatorType,
  ) => {
    if (!context || !master) return;
    const tone = new OscillatorNode(context, { frequency, type });
    const gain = new GainNode(context, { gain: 0 });
    gain.gain.setValueAtTime(0, at);
    gain.gain.linearRampToValueAtTime(loud, at + 0.006);
    gain.gain.exponentialRampToValueAtTime(1e-4, at + length);
    tone.connect(gain).connect(master);
    tone.start(at);
    tone.stop(at + length + 0.02);
  };

  /** Noise through a filter, dying over `length` seconds. */
  const burst = (type: BiquadFilterType, frequency: number, loud: number, length: number) => {
    if (!context || !master || !noise) return;
    const now = context.currentTime;
    const source = new AudioBufferSourceNode(context, { buffer: noise });
    const filter = new BiquadFilterNode(context, { type, frequency, Q: 0.6 });
    const gain = new GainNode(context, { gain: loud });
    gain.gain.setValueAtTime(loud, now);
    gain.gain.exponentialRampToValueAtTime(1e-3, now + length);
    source.connect(filter).connect(gain).connect(master);
    source.start(now, Math.random() * (3 - length), length);
  };

  return {
    open,
    set on(value: boolean) {
      on = value;
    },
    /** A shade met its stop: a plastic clack, lower when it shuts. */
    click(opened: boolean, force: number) {
      if (!context || !master || !noise) return;
      const now = context.currentTime;
      const loud = Math.min(force / 3, 1) * 0.5;
      const snap = new AudioBufferSourceNode(context, { buffer: noise, playbackRate: 5 });
      const band = new BiquadFilterNode(context, {
        type: 'bandpass',
        frequency: opened ? 2300 : 1500,
        Q: 1.4,
      });
      const gain = new GainNode(context, { gain: loud * 2.4 });
      gain.gain.setValueAtTime(loud * 2.4, now);
      gain.gain.exponentialRampToValueAtTime(1e-3, now + 0.045);
      snap.connect(band).connect(gain).connect(master);
      snap.start(now, Math.random() * 2, 0.06);
      strike(opened ? 210 : 145, now, loud * 0.7, 0.09, 'triangle');
    },
    /** Paper slapped on a wall. */
    slap() {
      burst('lowpass', 1900, 0.9, 0.09);
      if (context) strike(92, context.currentTime, 0.4, 0.12, 'sine');
    },
    /** Thunder, through a wall and a pane. */
    thunder() {
      burst('lowpass', 130, 1.5, 2.6);
    },
    chime(kind: 'buy' | 'print') {
      if (!context) return;
      const now = context.currentTime + 0.02;
      const notes = kind === 'buy' ? [HIGH, LOW] : [LOW];
      notes.forEach((note, i) => {
        strike(note, now + i * 0.42, 0.2, 1.7, 'sine');
        strike(note * 2.01, now + i * 0.42, 0.05, 0.9, 'sine');
      });
    },
    /**
     * How fast a shade runs on its rails, how much of the sky is let in, and whether somebody has
     * the cabin. Call it each frame: the sound fades by itself half a second after the last.
     */
    update(speed: number, light: number, awake: boolean) {
      if (!context || !master || !rail || !rush) return;
      const now = context.currentTime;
      master.gain.cancelScheduledValues(now);
      master.gain.setTargetAtTime(on && awake ? LOUD : 0, now, 0.15);
      master.gain.setTargetAtTime(0, now + 0.5, 0.15);
      rail.gain.setTargetAtTime(Math.min(Math.abs(speed) * 0.16, 0.22), now, 0.02);
      rush.gain.setTargetAtTime(HUM * (1 + light * 0.5), now, 0.3);
    },
    destroy() {
      void context?.close();
      context = undefined;
    },
  };
}
