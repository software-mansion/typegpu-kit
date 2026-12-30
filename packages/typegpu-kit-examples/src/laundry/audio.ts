// Washing day by ear, all synthesized: pegs, a squeaking pulley, wet flaps, wind and two animals

export interface Sound {
  /** Starts the sound at a gesture, as browsers ask. Does nothing without Web Audio. */
  wake(): void;
  pop(side: number): void;
  land(side: number, wet: number): void;
  squeak(side: number, speed: number): void;
  /** A phone against a wall, twice. */
  buzz(side: number): void;
  meow(): void;
  coo(): void;
  /** Follows the wind, from 0 to 1, and the washing still out in it. */
  air(gust: number, out: number): void;
  setOn(on: boolean): void;
  destroy(): void;
}

const LOUD = 0.5;

export function createSound(): Sound {
  let context: AudioContext | undefined;
  let master: GainNode | undefined;
  let noise: AudioBuffer | undefined;
  let wind: { gain: GainNode; filter: BiquadFilterNode } | undefined;
  let on = true;
  let squeaked = 0;
  let flapped = 0;

  const wake = () => {
    if (context) {
      if (context.state === 'suspended') void context.resume();
      return;
    }
    if (typeof AudioContext === 'undefined') return;
    context = new AudioContext();
    master = context.createGain();
    master.gain.value = on ? LOUD : 0;
    const limiter = context.createDynamicsCompressor();
    limiter.threshold.value = -14;
    limiter.ratio.value = 9;
    master.connect(limiter).connect(context.destination);

    noise = context.createBuffer(1, context.sampleRate * 2, context.sampleRate);
    const samples = noise.getChannelData(0);
    for (let i = 0; i < samples.length; i++) samples[i] = Math.random() * 2 - 1;
    const hiss = context.createBufferSource();
    hiss.buffer = noise;
    hiss.loop = true;
    const filter = context.createBiquadFilter();
    filter.type = 'bandpass';
    filter.frequency.value = 320;
    filter.Q.value = 0.6;
    const gain = context.createGain();
    gain.gain.value = 0;
    hiss.connect(filter).connect(gain).connect(master);
    hiss.start();
    wind = { gain, filter };
  };

  /** An envelope at `side` that rises in `attack` seconds and dies away over `fade`. */
  const voice = (side: number, loud: number, attack: number, fade: number, after = 0) => {
    const at = context!.currentTime + after;
    const gain = context!.createGain();
    gain.gain.setValueAtTime(0.0001, at);
    gain.gain.exponentialRampToValueAtTime(loud, at + attack);
    gain.gain.exponentialRampToValueAtTime(0.0001, at + attack + fade);
    const pan = context!.createStereoPanner();
    pan.pan.value = Math.min(Math.max(side, -1), 1) * 0.8;
    gain.connect(pan).connect(master!);
    return { gain, at, end: at + attack + fade + 0.05 };
  };
  const tone = (
    type: OscillatorType,
    from: number,
    to: number,
    { gain, at, end }: ReturnType<typeof voice>,
  ) => {
    const wave = context!.createOscillator();
    wave.type = type;
    wave.frequency.setValueAtTime(from, at);
    wave.frequency.exponentialRampToValueAtTime(to, end);
    wave.connect(gain);
    wave.start(at);
    wave.stop(end);
    return wave;
  };
  const burst = (low: number, sharp: number, { gain, at, end }: ReturnType<typeof voice>) => {
    const source = context!.createBufferSource();
    source.buffer = noise!;
    const filter = context!.createBiquadFilter();
    filter.type = 'bandpass';
    filter.frequency.value = low;
    filter.Q.value = sharp;
    source.connect(filter).connect(gain);
    source.start(at, Math.random());
    source.stop(end);
  };
  const ready = () => on && context !== undefined && context.state === 'running';

  return {
    wake,
    pop(side) {
      if (!ready()) return;
      const pitch = 0.9 + Math.random() * 0.25;
      tone('sine', 1500 * pitch, 900 * pitch, voice(side, 0.4, 0.002, 0.07));
      tone('triangle', 620 * pitch, 380 * pitch, voice(side, 0.3, 0.002, 0.1));
      burst(2600, 1.2, voice(side, 0.22, 0.001, 0.03));
    },
    land(side, wet) {
      if (!ready()) return;
      burst(260 - wet * 90, 0.8, voice(side, 0.5, 0.012, 0.22));
      if (wet > 0.01) burst(1400, 0.7, voice(side, 0.1 * wet, 0.01, 0.16, 0.03));
    },
    squeak(side, speed) {
      if (!ready() || context!.currentTime - squeaked < 0.23) return;
      squeaked = context!.currentTime;
      const pitch = 1250 + speed * 90 + Math.random() * 160;
      tone('triangle', pitch, pitch * 1.35, voice(side, 0.045, 0.03, 0.09));
      tone('sine', pitch * 2.02, pitch * 2.6, voice(side, 0.02, 0.03, 0.07, 0.05));
    },
    buzz(side) {
      if (!ready()) return;
      for (const after of [0, 0.5]) {
        tone('sawtooth', 148, 144, voice(side, 0.09, 0.015, 0.34, after));
        tone('square', 74, 73, voice(side, 0.05, 0.015, 0.34, after));
      }
    },
    meow() {
      if (!ready()) return;
      const filter = context!.createBiquadFilter();
      const sung = voice(0, 0.16, 0.09, 0.5);
      filter.type = 'bandpass';
      filter.Q.value = 3;
      filter.frequency.setValueAtTime(700, sung.at);
      filter.frequency.linearRampToValueAtTime(1500, sung.at + 0.2);
      filter.frequency.linearRampToValueAtTime(600, sung.end);
      const wave = context!.createOscillator();
      wave.type = 'sawtooth';
      wave.frequency.setValueAtTime(420, sung.at);
      wave.frequency.linearRampToValueAtTime(640, sung.at + 0.18);
      wave.frequency.linearRampToValueAtTime(390, sung.end);
      wave.connect(filter).connect(sung.gain);
      wave.start(sung.at);
      wave.stop(sung.end);
    },
    coo() {
      if (!ready()) return;
      for (const [k, pitch] of [360, 430, 350].entries()) {
        tone('sine', pitch, pitch * 0.94, voice(0.1, 0.13, 0.05, k === 1 ? 0.28 : 0.14, k * 0.22));
      }
    },
    air(gust, out) {
      if (!ready() || !wind) return;
      const now = context!.currentTime;
      wind.gain.gain.setTargetAtTime(0.02 + gust * 0.5, now, 0.15);
      wind.filter.frequency.setTargetAtTime(280 + gust * 620, now, 0.2);
      const pause = 0.5 - gust * 0.42;
      if (now - flapped < pause * (0.7 + Math.random() * 0.8)) return;
      flapped = now;
      const loud = out * (0.03 + gust * 0.3);
      if (loud > 0.004) {
        burst(180 + Math.random() * 380, 0.9, voice(Math.random() * 2 - 1, loud, 0.012, 0.11));
      }
    },
    setOn(next) {
      on = next;
      if (context && master) master.gain.setTargetAtTime(on ? LOUD : 0, context.currentTime, 0.05);
    },
    destroy() {
      void context?.close();
      context = undefined;
    },
  };
}
