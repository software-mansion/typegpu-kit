import { DURATION } from './act.ts';
import { between } from './math.ts';
import type { Cue, Director, Heard } from './director.ts';

/** Seconds of the noise the sounds are cut from. */
const NOISE = 2;
/** The loudest the player gets. */
const LEVEL = 0.55;
/** Claps in a round of applause, and the seconds they are spread over. */
const CLAPS = { count: 90, over: 2.3 };

interface Tone {
  readonly from: number;
  readonly to: number;
  readonly seconds: number;
  readonly gain: number;
  readonly type?: OscillatorType;
  readonly after?: number;
}
interface Hiss {
  readonly band: number;
  readonly to?: number;
  readonly q?: number;
  readonly seconds: number;
  readonly gain: number;
  readonly attack?: number;
  readonly after?: number;
}

/**
 * The theatre's sounds, made as they are needed: velvet, rope over a pulley, the thump of a
 * weighted hem, and a small audience. Silent where there is no `AudioContext`, and until a press.
 */
export function createAudio(): Heard & {
  on: boolean;
  wake(): void;
  /** Follows the cloth. An unattended player falls silent. */
  update(state: Director['state'], dt: number, alone: boolean): void;
  close(): void;
} {
  let context: AudioContext | undefined;
  let master: GainNode | undefined;
  let noise: AudioBuffer | undefined;
  let rustle: { gain: GainNode; filter: BiquadFilterNode } | undefined;
  let hauled = 0;
  let show = 0;
  let turned = 0;
  /** Whether nobody listens. */
  let unheard = false;
  /** When the applause has died down. */
  let quietAt = 0;

  const start = () => {
    if (typeof AudioContext === 'undefined') return;
    context = new AudioContext();
    const limiter = context.createDynamicsCompressor();
    limiter.threshold.value = -12;
    limiter.ratio.value = 12;
    master = context.createGain();
    master.gain.value = LEVEL;
    master.connect(limiter).connect(context.destination);
    noise = context.createBuffer(1, context.sampleRate * NOISE, context.sampleRate);
    const samples = noise.getChannelData(0);
    for (let i = 0; i < samples.length; i++) samples[i] = Math.random() * 2 - 1;

    // Velvet moving: one loop of noise, as loud as the cloth is quick
    const loop = context.createBufferSource();
    loop.buffer = noise;
    loop.loop = true;
    const filter = context.createBiquadFilter();
    filter.type = 'bandpass';
    filter.frequency.value = 420;
    filter.Q.value = 0.6;
    const gain = context.createGain();
    gain.gain.value = 0;
    loop.connect(filter).connect(gain).connect(master);
    loop.start();
    rustle = { gain, filter };
  };

  const envelope = (at: number, seconds: number, level: number, attack: number) => {
    const gain = context!.createGain();
    gain.gain.setValueAtTime(0.0001, at);
    gain.gain.linearRampToValueAtTime(level, at + attack);
    gain.gain.exponentialRampToValueAtTime(0.0001, at + seconds);
    gain.connect(master!);
    return gain;
  };

  const tone = ({ from, to, seconds, gain, type = 'sine', after = 0 }: Tone) => {
    if (!context) return;
    const at = context.currentTime + after;
    const voice = context.createOscillator();
    voice.type = type;
    voice.frequency.setValueAtTime(from, at);
    voice.frequency.exponentialRampToValueAtTime(to, at + seconds * 0.85);
    voice.connect(envelope(at, seconds, gain, 0.008));
    voice.start(at);
    voice.stop(at + seconds + 0.05);
  };

  const hiss = ({ band, to = band, q = 1, seconds, gain, attack = 0.006, after = 0 }: Hiss) => {
    if (!context) return;
    const at = context.currentTime + after;
    const source = context.createBufferSource();
    source.buffer = noise!;
    const filter = context.createBiquadFilter();
    filter.type = 'bandpass';
    filter.Q.value = q;
    filter.frequency.setValueAtTime(band, at);
    filter.frequency.exponentialRampToValueAtTime(to, at + seconds);
    source.connect(filter).connect(envelope(at, seconds, gain, attack));
    source.start(at, Math.random() * (NOISE - seconds > 0 ? NOISE - seconds : 0));
    source.stop(at + seconds + 0.05);
  };

  const applause = (level: number) => {
    // A scrub back and forth over the bow starts no second round
    if (!context || context.currentTime < quietAt) return;
    quietAt = context.currentTime + CLAPS.over;
    for (let k = 0; k < CLAPS.count; k++) {
      const t = Math.random() ** 1.4;
      hiss({
        band: 900 + Math.random() * 1500,
        q: 1.6,
        seconds: 0.05 + Math.random() * 0.03,
        gain: level * (0.05 + Math.random() * 0.09) * (1 - t * 0.7),
        attack: 0.002,
        after: t * CLAPS.over,
      });
    }
  };

  const cues: Record<Cue, (level: number) => void> = {
    press() {
      hiss({ band: 2400, q: 2, seconds: 0.035, gain: 0.35, attack: 0.001 });
      tone({ from: 190, to: 120, seconds: 0.06, gain: 0.2 });
    },
    open() {
      hiss({ band: 260, to: 900, q: 0.7, seconds: 1.1, gain: 0.3, attack: 0.25 });
    },
    shut() {
      hiss({ band: 1100, to: 240, q: 0.6, seconds: 0.55, gain: 0.6, attack: 0.04 });
      tone({ from: 96, to: 42, seconds: 0.42, gain: 0.6, after: 0.34 });
      hiss({ band: 180, q: 0.8, seconds: 0.25, gain: 0.6, after: 0.34 });
      // A disappointed row or two
      hiss({ band: 620, to: 380, q: 5, seconds: 0.8, gain: 0.34, attack: 0.16, after: 0.42 });
      hiss({ band: 980, to: 640, q: 6, seconds: 0.75, gain: 0.2, attack: 0.18, after: 0.47 });
    },
    poke() {
      tone({ from: 300, to: 560, seconds: 0.14, gain: 0.22, type: 'triangle' });
    },
    fright() {
      tone({ from: 420, to: 880, seconds: 0.16, gain: 0.25, type: 'triangle' });
      tone({ from: 880, to: 700, seconds: 0.2, gain: 0.16, type: 'triangle', after: 0.13 });
    },
    snatch() {
      hiss({ band: 500, to: 2200, q: 0.8, seconds: 0.22, gain: 0.6, attack: 0.05 });
      tone({ from: 100, to: 50, seconds: 0.3, gain: 0.45, after: 0.24 });
    },
    change() {
      for (let k = 0; k < 7; k++) {
        const after = 0.45 + k * 0.29 + Math.random() * 0.08;
        tone({ from: 120 + Math.random() * 60, to: 60, seconds: 0.14, gain: 0.35, after });
        hiss({ band: 700, q: 2, seconds: 0.07, gain: 0.2, after });
      }
    },
    slip() {
      tone({ from: 1050, to: 260, seconds: 0.42, gain: 0.16, type: 'triangle' });
    },
    gulp() {
      tone({ from: 340, to: 90, seconds: 0.18, gain: 0.45 });
      tone({ from: 120, to: 260, seconds: 0.12, gain: 0.3, after: 0.2 });
    },
    honk() {
      tone({ from: 330, to: 300, seconds: 0.16, gain: 0.3, type: 'square' });
      tone({ from: 440, to: 250, seconds: 0.2, gain: 0.3, type: 'sawtooth', after: 0.13 });
    },
    muffle() {
      tone({ from: 110, to: 60, seconds: 0.12, gain: 0.5 });
      hiss({ band: 260, q: 0.8, seconds: 0.1, gain: 0.3 });
    },
    pop(level) {
      hiss({ band: 3200, q: 3, seconds: 0.04, gain: 0.5, attack: 0.001 });
      tone({ from: 420 + level * 520, to: 180, seconds: 0.09, gain: 0.3, type: 'triangle' });
    },
    hook(level) {
      hiss({ band: 4200, q: 6, seconds: 0.03, gain: 0.4, attack: 0.001 });
      tone({ from: 700 + level * 700, to: 640 + level * 700, seconds: 0.05, gain: 0.12 });
    },
    bow: () => applause(1),
    end: () => applause(0.7),
  };

  return {
    on: true,
    cue(name, level = 1) {
      if (context && this.on && !unheard) cues[name](level);
    },
    /** Starts the sound at a press or a stroke, as browsers require. */
    wake() {
      if (!context) start();
      else if (context.state === 'suspended') void context.resume();
    },
    update(state, dt, alone) {
      if (!context || !rustle || !master || dt <= 0) return;
      unheard = alone;
      const at = context.currentTime;
      const level = this.on && !alone ? LEVEL * state.volume * 1.4 : 0;
      master.gain.setTargetAtTime(level, at, alone ? 0.4 : 0.03);
      const haul = Math.abs(state.hauled - hauled) / dt;
      const drag = state.scrubbing ? Math.abs(state.show - show) / dt / DURATION : 0;
      const pull = state.grip > 0 ? state.haste * 0.5 : 0;
      const quick = between(Math.max(haul * 0.5, drag * 0.9, pull), 0, 1);
      // It dies away by itself, should no frame follow
      rustle.gain.gain.cancelScheduledValues(at);
      rustle.gain.gain.setTargetAtTime(quick * 0.5, at, 0.05);
      rustle.gain.gain.setTargetAtTime(0, at + 0.15, 0.08);
      rustle.filter.frequency.setTargetAtTime(360 + quick * 900, at, 0.06);
      // The pulley ticks as the rope runs over it
      turned += Math.min(0.12, Math.abs(state.hauled - hauled) + drag * dt * 1.2);
      if (turned > 0.055 && (state.playing || state.scrubbing)) {
        turned = 0;
        hiss({ band: 1500 + Math.random() * 500, q: 9, seconds: 0.05, gain: 0.5, attack: 0.001 });
        tone({ from: 700 + Math.random() * 90, to: 640, seconds: 0.07, gain: 0.03 });
      }
      hauled = state.hauled;
      show = state.show;
    },
    close() {
      void context?.close();
      context = undefined;
    },
  };
}
