// The river's rush, the thump of logs and a giggle, synthesised once the user has touched the scene

export type Sound = 'slam' | 'pat' | 'burst' | 'giggle' | 'creak' | 'done' | 'land';

/** Seconds of noise that loop. */
const LOOP = 2;
const LOUD = 0.5;

export function createAudio() {
  let context: AudioContext | undefined;
  let master: GainNode | undefined;
  let noise: AudioBuffer | undefined;
  let muted = false;
  let river: { gain: GainNode; filter: BiquadFilterNode } | undefined;

  const wake = () => {
    if (context) {
      if (context.state === 'suspended') void context.resume();
      return;
    }
    if (typeof AudioContext === 'undefined') return;
    context = new AudioContext();
    const limiter = context.createDynamicsCompressor();
    limiter.threshold.value = -14;
    limiter.ratio.value = 12;
    master = context.createGain();
    master.gain.value = muted ? 0 : LOUD;
    master.connect(limiter).connect(context.destination);

    noise = context.createBuffer(1, context.sampleRate * LOOP, context.sampleRate);
    const samples = noise.getChannelData(0);
    for (let i = 0; i < samples.length; i++) samples[i] = Math.random() * 2 - 1;
    const source = context.createBufferSource();
    source.buffer = noise;
    source.loop = true;
    const filter = context.createBiquadFilter();
    filter.type = 'bandpass';
    filter.frequency.value = 500;
    filter.Q.value = 0.4;
    const gain = context.createGain();
    gain.gain.value = 0;
    source.connect(filter).connect(gain).connect(master);
    source.start();
    river = { gain, filter };
  };

  /** A tone that glides from one pitch to another and dies away. */
  const note = (
    from: number,
    to: number,
    after: number,
    length: number,
    loud: number,
    type: OscillatorType = 'sine',
  ) => {
    if (!context || !master) return;
    const start = context.currentTime + after;
    const tone = context.createOscillator();
    const gain = context.createGain();
    tone.type = type;
    tone.frequency.setValueAtTime(from, start);
    tone.frequency.exponentialRampToValueAtTime(to, start + length);
    gain.gain.setValueAtTime(0, start);
    gain.gain.linearRampToValueAtTime(loud, start + 0.008);
    gain.gain.exponentialRampToValueAtTime(0.0005, start + length);
    tone.connect(gain).connect(master);
    tone.start(start);
    tone.stop(start + length + 0.05);
  };

  /** A burst of filtered noise. */
  const hiss = (pitch: number, length: number, loud: number, attack = 0.005) => {
    if (!context || !master || !noise) return;
    const start = context.currentTime;
    const source = context.createBufferSource();
    source.buffer = noise;
    source.loop = true;
    const filter = context.createBiquadFilter();
    filter.type = 'lowpass';
    filter.frequency.setValueAtTime(pitch, start);
    filter.frequency.exponentialRampToValueAtTime(pitch * 0.3, start + length);
    const gain = context.createGain();
    gain.gain.setValueAtTime(0, start);
    gain.gain.linearRampToValueAtTime(loud, start + attack);
    gain.gain.exponentialRampToValueAtTime(0.0005, start + length);
    source.connect(filter).connect(gain).connect(master);
    source.start(start, Math.random() * LOOP);
    source.stop(start + length + 0.05);
  };

  const sounds: Record<Sound, (at: number) => void> = {
    slam(at) {
      note(150 + at * 35, 48, 0, 0.28, 0.9);
      note(420 + at * 90, 210, 0, 0.09, 0.3, 'triangle');
      hiss(2600, 0.4, 0.4);
    },
    pat() {
      note(230, 120, 0, 0.09, 0.4, 'triangle');
      hiss(1400, 0.08, 0.2);
    },
    land() {
      note(110, 38, 0, 0.35, 0.9);
      hiss(900, 0.3, 0.4);
    },
    creak() {
      for (let k = 0; k < 5; k++) note(95 + k * 9, 70 + k * 11, k * 0.21, 0.16, 0.12, 'sawtooth');
    },
    burst() {
      note(90, 28, 0, 0.8, 0.9);
      hiss(3200, 2.4, 0.75, 0.05);
    },
    giggle() {
      for (let k = 0; k < 7; k++)
        note(620 + (k % 3) * 90, 880 + (k % 2) * 120, k * 0.1, 0.075, 0.16, 'triangle');
    },
    done() {
      [523, 659, 784, 1047].forEach((pitch, k) =>
        note(pitch, pitch, k * 0.075, 0.5, 0.2, 'triangle'),
      );
    },
  };

  return {
    /** Starts the sound, from a user's touch. */
    wake,
    play(sound: Sound, at = 0) {
      if (context) sounds[sound](at);
    },
    /** Follows the water leaving the bar. */
    flow(out: number, rain: number) {
      if (!context || !river) return;
      const loud = Math.min(0.02 + Math.max(out, 0) * 0.06 + rain * 0.008, 0.26);
      river.gain.gain.setTargetAtTime(loud, context.currentTime, 0.15);
      river.filter.frequency.setTargetAtTime(
        380 + Math.min(out, 4) * 260,
        context.currentTime,
        0.2,
      );
    },
    mute(on: boolean) {
      muted = on;
      if (context) master?.gain.setTargetAtTime(on ? 0 : LOUD, context.currentTime, 0.03);
    },
    close() {
      void context?.close();
      context = undefined;
      master = undefined;
      river = undefined;
    },
  };
}

export type Audio = ReturnType<typeof createAudio>;
