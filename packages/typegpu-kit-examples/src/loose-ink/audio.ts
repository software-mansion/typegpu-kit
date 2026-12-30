/** Kinds of bead the sound is made from, and the most that ring in a frame. */
const KINDS = 9;
const RINGING = 9;
const VOLUME = 0.5;

/** A bead striking a hard floor: a click and two short partials that die within 60 ms. */
function strike(context: AudioContext, size: number): AudioBuffer {
  const rate = context.sampleRate;
  const buffer = context.createBuffer(1, Math.ceil(rate * 0.09), rate);
  const out = buffer.getChannelData(0);
  const pitch = 5200 - 3300 * size;
  for (let i = 0; i < out.length; i++) {
    const t = i / rate;
    const attack = Math.min(1, t / 0.0004);
    const body = Math.sin(2 * Math.PI * pitch * t) * Math.exp(-t * (90 - 40 * size));
    const ring = Math.sin(2 * Math.PI * pitch * 2.63 * t) * Math.exp(-t * 170) * 0.4;
    const click = (Math.random() * 2 - 1) * Math.exp(-t * 1400) * 0.5;
    out[i] = attack * (body + ring + click) * 0.5;
  }
  return buffer;
}

/** The sound of spilled beads, silent until `wake`, and where there is no Web Audio. */
export function createSound() {
  let context: AudioContext | undefined;
  let out: GainNode | undefined;
  let beads: AudioBuffer[] = [];

  const play = (rate: number, loudness: number, within: number) => {
    if (!context || !out) return;
    const source = context.createBufferSource();
    source.buffer = beads[Math.floor(Math.random() * beads.length)]!;
    source.playbackRate.value = rate;
    const gain = context.createGain();
    gain.gain.value = loudness;
    const pan = context.createStereoPanner();
    pan.pan.value = (Math.random() * 2 - 1) * 0.7;
    source.connect(gain).connect(pan).connect(out);
    source.start(context.currentTime + Math.random() * within);
  };
  /** Rings `count` beads that struck at once: more of them, then louder ones. */
  const ring = (count: number, rate: number, loudness: number) => {
    if (count <= 0 || context?.state !== 'running') return;
    const voices = Math.min(RINGING, Math.ceil(Math.sqrt(count)));
    const each = loudness * Math.min(1, 0.35 + Math.sqrt(count / voices) * 0.12);
    for (let i = 0; i < voices; i++) {
      play(rate * (0.8 + Math.random() * 0.45), each * (0.35 + Math.random() * 0.65), 0.035);
    }
  };

  return {
    /** Starts the sound, from a press or a drag. */
    wake() {
      if (typeof AudioContext === 'undefined') return;
      if (!context) {
        context = new AudioContext();
        const limiter = context.createDynamicsCompressor();
        limiter.threshold.value = -16;
        limiter.ratio.value = 12;
        limiter.attack.value = 0.002;
        out = context.createGain();
        out.gain.value = VOLUME;
        out.connect(limiter).connect(context.destination);
        const made = context;
        beads = Array.from({ length: KINDS }, (_, i) => strike(made, i / (KINDS - 1)));
      }
      if (context.state === 'suspended') void context.resume();
    },
    /** `count` beads struck the floor. */
    fall: (count: number) => ring(count, 1, 0.55),
    /** `count` beads clicked into place, higher the more of the ink is back. */
    place: (count: number, back: number) => ring(count * 0.2, 1.1 + back * 0.9, 0.16),
    destroy() {
      void context?.close();
      context = undefined;
    },
  };
}
