// The week's sounds, made from noise and sines: the shower, the lake, and meetings that knock

/** What the sounds follow each frame. */
export interface Heard {
  /** Rain and water running over the edge, from 0 to 1. */
  readonly rain: number;
  readonly spill: number;
  readonly loud: boolean;
}

const LEVEL = 0.5;

const noise = (audio: AudioContext) => {
  const buffer = audio.createBuffer(1, audio.sampleRate * 2, audio.sampleRate);
  const samples = buffer.getChannelData(0);
  let low = 0;
  for (let i = 0; i < samples.length; i++) {
    const white = Math.random() * 2 - 1;
    low = low * 0.92 + white * 0.08;
    samples[i] = white * 0.35 + low * 1.6;
  }
  return buffer;
};

/**
 * Opens the sound at the first press, as browsers ask, and stays silent where there is no
 * `AudioContext`.
 */
export function createSounds() {
  let context: AudioContext | undefined;
  let out: GainNode;
  let rain: GainNode;
  let spill: GainNode;

  /** A looping band of noise whose gain follows the scene. */
  const bed = (audio: AudioContext, buffer: AudioBuffer, hz: number, q: number, rate: number) => {
    const source = audio.createBufferSource();
    source.buffer = buffer;
    source.loop = true;
    source.playbackRate.value = rate;
    const band = audio.createBiquadFilter();
    band.type = 'bandpass';
    band.frequency.value = hz;
    band.Q.value = q;
    const gain = audio.createGain();
    gain.gain.value = 0;
    source.connect(band).connect(gain).connect(out);
    source.start();
    return gain;
  };

  const note = (from: number, to: number, seconds: number, level: number, type: OscillatorType) => {
    if (!context) return;
    const now = context.currentTime;
    const tone = context.createOscillator();
    tone.type = type;
    tone.frequency.setValueAtTime(from, now);
    tone.frequency.exponentialRampToValueAtTime(to, now + seconds);
    const gain = context.createGain();
    gain.gain.setValueAtTime(0, now);
    gain.gain.linearRampToValueAtTime(level, now + 0.012);
    gain.gain.exponentialRampToValueAtTime(0.0008, now + seconds);
    tone.connect(gain).connect(out);
    tone.start(now);
    tone.stop(now + seconds + 0.02);
  };

  return {
    /** Call from a press or a drag. */
    open() {
      if (context || typeof AudioContext === 'undefined') return;
      context = new AudioContext();
      const limiter = context.createDynamicsCompressor();
      limiter.threshold.value = -14;
      limiter.ratio.value = 12;
      out = context.createGain();
      out.gain.value = 0;
      out.connect(limiter).connect(context.destination);
      const buffer = noise(context);
      rain = bed(context, buffer, 2600, 0.4, 1.1);
      spill = bed(context, buffer, 520, 0.6, 0.7);
    },
    follow({ rain: falling, spill: spilling, loud }: Heard) {
      if (!context) return;
      const now = context.currentTime;
      out.gain.setTargetAtTime(loud ? LEVEL : 0, now, 0.08);
      rain.gain.setTargetAtTime(falling * 0.16, now, 0.2);
      spill.gain.setTargetAtTime(spilling * 0.2, now, 0.3);
    },
    /** A meeting comes loose, with a pop like a cork. */
    pop(weight: number) {
      note(150 + 120 * weight, 420 + 260 * weight, 0.13, 0.32, 'sine');
    },
    /** A meeting goes over the edge. */
    gone() {
      note(620, 130, 0.5, 0.14, 'triangle');
    },
    /** A meeting lands in its slot. */
    land(weight: number) {
      note(190 - 70 * weight, 62, 0.16, 0.42, 'sine');
    },
    quack() {
      note(520, 300, 0.12, 0.16, 'sawtooth');
      note(1040, 610, 0.1, 0.05, 'square');
    },
    close() {
      void context?.close();
      context = undefined;
    },
  };
}

export type Sounds = ReturnType<typeof createSounds>;
