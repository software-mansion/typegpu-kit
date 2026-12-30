const LOUD = 0.4;

/**
 * The camera's sounds, made as they play: ticks of the dial, the shutter, a print sliding out, and
 * a chord for a pose. Silent until `wake`, which a browser allows only during a press.
 */
export function createAudio() {
  let context: AudioContext | undefined;
  let out: GainNode | undefined;
  let noise: AudioBuffer | undefined;
  let on = true;

  const swell = (node: AudioNode, peak: number, attack: number, decay: number, wait: number) => {
    const at = context!.currentTime + wait;
    const gain = new GainNode(context!, { gain: 0 });
    gain.gain.setValueAtTime(0, at);
    gain.gain.linearRampToValueAtTime(peak, at + attack);
    gain.gain.setTargetAtTime(0, at + attack, decay / 4);
    node.connect(gain).connect(out!);
    return { at, end: at + attack + decay * 1.6 };
  };
  const hiss = (frequency: number, peak: number, attack: number, decay: number, wait = 0) => {
    if (!on || !context || !noise) return;
    const source = new AudioBufferSourceNode(context, { buffer: noise });
    const filter = new BiquadFilterNode(context, { type: 'bandpass', frequency, Q: 1.1 });
    source.connect(filter);
    const { at, end } = swell(filter, peak, attack, decay, wait);
    source.start(at, Math.random() * 0.4);
    source.stop(end);
  };
  const note = (frequency: number, peak: number, attack: number, decay: number, wait = 0) => {
    if (!on || !context) return;
    const source = new OscillatorNode(context, { type: 'triangle', frequency });
    const { at, end } = swell(source, peak, attack, decay, wait);
    source.start(at);
    source.stop(end);
  };

  return {
    set on(value: boolean) {
      on = value;
    },
    /** Starts the sound; call it while a press or a stroke is handled. */
    wake() {
      if (!on || typeof AudioContext === 'undefined') return;
      if (context?.state === 'suspended') void context.resume();
      if (context) return;
      context = new AudioContext();
      void context.resume();
      const limiter = new DynamicsCompressorNode(context, { threshold: -12, ratio: 12 });
      out = new GainNode(context, { gain: LOUD });
      out.connect(limiter).connect(context.destination);
      noise = new AudioBuffer({ length: context.sampleRate, sampleRate: context.sampleRate });
      const samples = noise.getChannelData(0);
      for (let i = 0; i < samples.length; i++) samples[i] = Math.random() * 2 - 1;
    },
    tick: () => hiss(3800, 0.16, 0.001, 0.03),
    shutter() {
      hiss(2400, 0.7, 0.001, 0.05);
      hiss(1300, 0.6, 0.001, 0.08, 0.07);
      hiss(700, 0.12, 0.12, 0.5, 0.16);
    },
    /** A chord that climbs with each pose of a row. */
    pose(k: number) {
      const root = 392 * 2 ** ([0, 2, 5][k % 3]! / 12);
      [1, 1.25, 1.5, 2].forEach((ratio, i) => note(root * ratio, 0.13, 0.008, 0.9, i * 0.045));
    },
    destroy() {
      void context?.close();
      context = undefined;
    },
  };
}
