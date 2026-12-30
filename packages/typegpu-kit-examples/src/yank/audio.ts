// What the trick sounds like: silk running over an edge, glazed icons knocking on glass and a coin
// ringing. All of it is made here, and none of it plays before the first press

import type { d } from 'typegpu';
import { COIN, COUNT, THINGS, type Body } from './stage.ts';

/** Partials of a knock over its lowest, and how loud each is: glazed clay, and a coin's metal. */
const CLAY = [
  [1, 0.6],
  [2.32, 0.28],
  [4.25, 0.12],
] as const;
const METAL = [
  [1, 0.34],
  [1.52, 0.3],
  [2.41, 0.22],
  [3.77, 0.14],
] as const;
/** The softest knock heard, in metres per second, and the rise in one that makes a new one. */
const HEARD = 0.12;
/** Seconds between two knocks of one thing. */
const APART = 0.05;

const clamp = (x: number) => Math.min(Math.max(x, 0), 1);

/** Two seconds of noise, the same each time. */
const hiss = (context: AudioContext) => {
  const buffer = context.createBuffer(1, context.sampleRate * 2, context.sampleRate);
  const samples = buffer.getChannelData(0);
  let seed = 1;
  for (let i = 0; i < samples.length; i++) {
    seed = (Math.imul(seed, 1664525) + 1013904223) | 0;
    samples[i] = seed / 2 ** 31;
  }
  return buffer;
};

const build = () => {
  const context = new AudioContext();
  const master = new GainNode(context, { gain: 0 });
  const limiter = new DynamicsCompressorNode(context, {
    threshold: -14,
    knee: 8,
    ratio: 14,
    attack: 0.002,
    release: 0.12,
  });
  master.connect(limiter).connect(context.destination);

  // The cloth: noise in two bands, a hush below and the threads' hiss above
  const source = new AudioBufferSourceNode(context, { buffer: hiss(context), loop: true });
  const hush = new BiquadFilterNode(context, { type: 'bandpass', frequency: 420, Q: 0.7 });
  const threads = new BiquadFilterNode(context, { type: 'bandpass', frequency: 3200, Q: 0.5 });
  const low = new GainNode(context, { gain: 0 });
  const high = new GainNode(context, { gain: 0 });
  source.connect(hush).connect(low).connect(master);
  source.connect(threads).connect(high).connect(master);
  source.start();
  return { context, master, source, hush, threads, low, high };
};

export function createAudio() {
  let desk: ReturnType<typeof build> | undefined;
  const last = new Float32Array(COUNT);
  const since = new Float32Array(COUNT).fill(1);

  const strike = (k: number, force: number, scale: number) => {
    if (!desk) return;
    const { context, master } = desk;
    const now = context.currentTime;
    const metal = k === COIN;
    const { mass, at } = THINGS[k]!;
    // Heavier things ring lower, and slow motion drags every pitch down
    const slowed = 0.45 + 0.55 * scale;
    const pitch = (metal ? 2350 : 760 / Math.cbrt(mass / 0.42)) * (1 + (k % 5) * 0.045) * slowed;
    const lasts = (metal ? 0.7 : 0.13) / slowed;
    const loud = (metal ? 0.09 : 0.3) * clamp(force / 1.2) ** 0.8;
    const pan = new StereoPannerNode(context, { pan: clamp(at[0] + 0.5) * 1.2 - 0.6 });
    pan.connect(master);
    for (const [ratio, share] of metal ? METAL : CLAY) {
      const tone = new OscillatorNode(context, { frequency: pitch * ratio });
      const gain = new GainNode(context, { gain: 0 });
      gain.gain.setValueAtTime(0, now);
      gain.gain.linearRampToValueAtTime(loud * share, now + 0.003);
      gain.gain.exponentialRampToValueAtTime(1e-4, now + lasts / Math.sqrt(ratio));
      tone.connect(gain).connect(pan);
      tone.start(now);
      tone.stop(now + lasts);
    }
  };

  return {
    /** Starts the sound, from a press or a drag, where there is any. */
    wake() {
      if (typeof AudioContext === 'undefined') return;
      desk ??= build();
      if (desk.context.state === 'suspended') void desk.context.resume();
    },

    /** Follows the cloth, running at `speed` metres per second, while time runs at `scale`. */
    cloth(speed: number, scale: number, volume: number) {
      if (!desk) return;
      const { context, master, source, hush, threads, low, high } = desk;
      const now = context.currentTime;
      const rush = clamp(speed / 9);
      master.gain.setTargetAtTime(volume, now, 0.04);
      source.playbackRate.setTargetAtTime(0.35 + 0.65 * scale, now, 0.05);
      hush.frequency.setTargetAtTime((260 + 900 * rush) * (0.4 + 0.6 * scale), now, 0.05);
      threads.frequency.setTargetAtTime((1800 + 4200 * rush) * (0.35 + 0.65 * scale), now, 0.05);
      low.gain.setTargetAtTime(0.5 * rush ** 0.8, now, 0.035);
      high.gain.setTargetAtTime(0.16 * rush ** 0.7, now, 0.03);
    },

    /** Sounds the knocks that `bodies` took since the last time, `dt` seconds ago. */
    knocks(bodies: readonly d.Infer<typeof Body>[], dt: number, scale: number) {
      for (let k = 0; k < COUNT; k++) {
        const { knock } = bodies[k]!;
        since[k] = since[k]! + dt;
        if (knock > HEARD && knock > last[k]! * 1.15 + 0.03 && since[k]! > APART) {
          strike(k, knock, scale);
          since[k] = 0;
        }
        last[k] = knock;
      }
    },

    /** Rings the coin once it lies down. */
    ring: () => strike(COIN, 1.6, 1),

    close() {
      void desk?.context.close();
      desk = undefined;
    },
  };
}
