// The sound of clothes moving: a rustle that follows the wearer, steps on the studio floor and a
// soft thump when a garment lands, all made from noise and two oscillators

import { vec3, type Vec3 } from 'math';
import type { Pose } from './body.ts';
import type { FabricName } from './fabrics.ts';

/** How bright each cloth rustles, in hertz, and how loudly. */
const RUSTLE: Record<FabricName, readonly [number, number]> = {
  silk: [5200, 1],
  cotton: [2600, 0.8],
  jersey: [1500, 0.55],
  velvet: [950, 0.5],
};
const LOUDNESS = 0.5;

interface Sounds {
  readonly context: AudioContext;
  readonly out: GainNode;
  readonly noise: AudioBuffer;
  readonly rustle: GainNode;
  readonly tone: BiquadFilterNode;
}

function start(): Sounds {
  const context = new AudioContext();
  const limiter = context.createDynamicsCompressor();
  limiter.threshold.value = -14;
  limiter.ratio.value = 12;
  limiter.connect(context.destination);
  const out = context.createGain();
  out.gain.value = LOUDNESS;
  out.connect(limiter);

  // Two seconds of noise that swells and thins, so the loop never hisses evenly
  const noise = context.createBuffer(1, context.sampleRate * 2, context.sampleRate);
  const samples = noise.getChannelData(0);
  let grain = 0;
  for (let i = 0; i < samples.length; i++) {
    if (i % 90 === 0) grain = Math.random() ** 3;
    samples[i] = (Math.random() * 2 - 1) * (0.25 + grain * 0.75);
  }
  const loop = context.createBufferSource();
  loop.buffer = noise;
  loop.loop = true;
  const tone = context.createBiquadFilter();
  tone.type = 'bandpass';
  tone.Q.value = 0.5;
  const rustle = context.createGain();
  rustle.gain.value = 0;
  loop.connect(tone).connect(rustle).connect(out);
  loop.start();
  return { context, out, noise, rustle, tone };
}

/** Creates the sounds, silent until `wake` is called from a press, and always where there is none. */
export function createAudio() {
  let sounds: Sounds | undefined;
  let on = true;

  /** A burst of noise under `pitch` hertz, `long` seconds. */
  const puff = (pitch: number, long: number, loud: number) => {
    if (!sounds || !on) return;
    const { context, out, noise } = sounds;
    const now = context.currentTime;
    const source = context.createBufferSource();
    source.buffer = noise;
    const low = context.createBiquadFilter();
    low.type = 'lowpass';
    low.frequency.setValueAtTime(pitch, now);
    low.frequency.exponentialRampToValueAtTime(pitch * 0.35, now + long);
    const gain = context.createGain();
    gain.gain.setValueAtTime(0, now);
    gain.gain.linearRampToValueAtTime(loud, now + 0.012);
    gain.gain.exponentialRampToValueAtTime(0.0005, now + long);
    source.connect(low).connect(gain).connect(out);
    source.start(now, Math.random() * 1.5, long);
  };
  /** A sine falling from `high` to `low` hertz. */
  const knock = (high: number, low: number, long: number, loud: number) => {
    if (!sounds || !on) return;
    const { context, out } = sounds;
    const now = context.currentTime;
    const sine = context.createOscillator();
    sine.frequency.setValueAtTime(high, now);
    sine.frequency.exponentialRampToValueAtTime(low, now + long);
    const gain = context.createGain();
    gain.gain.setValueAtTime(0, now);
    gain.gain.linearRampToValueAtTime(loud, now + 0.006);
    gain.gain.exponentialRampToValueAtTime(0.0005, now + long);
    sine.connect(gain).connect(out);
    sine.start(now);
    sine.stop(now + long);
  };

  return {
    /** Starts the sound; browsers allow it only from a press. */
    wake() {
      if (typeof AudioContext === 'undefined') return;
      sounds ??= start();
      if (sounds.context.state === 'suspended') void sounds.context.resume();
    },
    set(enabled: boolean) {
      on = enabled;
      if (!on) sounds?.rustle.gain.setTargetAtTime(0, sounds.context.currentTime, 0.05);
    },

    /** How fast the clothes move, in metres a second, and what they are made of. */
    stir(speed: number, fabric: FabricName) {
      if (!sounds || !on) return;
      const now = sounds.context.currentTime;
      const [bright, loud] = RUSTLE[fabric];
      const amount = Math.min(1, speed / 2.6) ** 1.6;
      // Dies away by itself should the next frame not come
      const { gain } = sounds.rustle;
      gain.cancelScheduledValues(now);
      gain.setTargetAtTime(amount * loud * 0.32, now, 0.05);
      gain.setTargetAtTime(0, now + 0.15, 0.08);
      sounds.tone.frequency.setTargetAtTime(bright * (0.7 + amount * 0.6), now, 0.08);
    },
    /** A foot nobody sees comes down. */
    step() {
      knock(150, 62, 0.11, 0.3);
      puff(1500, 0.07, 0.1);
    },
    /** A garment lands in a heap. */
    fall() {
      knock(105, 44, 0.24, 0.4);
      puff(1300, 0.4, 0.4);
    },
    /** Cloth pulled out of a hand. */
    snatch() {
      puff(6500, 0.2, 0.3);
    },
    /** Something on the page is chosen. */
    tick() {
      knock(620, 480, 0.05, 0.1);
    },

    destroy() {
      if (sounds) void sounds.context.close();
      sounds = undefined;
    },
  };
}
export type Audio = ReturnType<typeof createAudio>;

/** Metres a sleeve or a hem swings round the wearer, and an ankle's height as the foot lands. */
const [SWING, DOWN] = [0.4, 0.1];

/**
 * Hears the wearer move: how fast the clothes go, in metres a second, and each foot landing, for
 * which it calls `landed`.
 */
export function createEar(audio: Audio, landed: (foot: Vec3) => void) {
  const limbs = ['handL', 'handR', 'tilt', 'bend', 'footL', 'footR'] as const;
  const last = limbs.map(() => vec3.create());
  const place = vec3.create();
  let heard = false;
  return (pose: Pose, dt: number) => {
    const now: Vec3 = [pose.x, pose.turn, pose.z];
    let speed = 0;
    if (heard && dt > 0) {
      const [handL, handR, tilt, bend] = limbs.map((limb, i) =>
        vec3.distance(pose[limb], last[i]!),
      );
      // Turned whole circles are taken off between acts
      const by = now[1] - place[1];
      const turn = Math.abs(Math.atan2(Math.sin(by), Math.cos(by))) + (tilt! + bend!) * 0.7;
      speed = Math.hypot(now[0] - place[0], now[2] - place[2]) + (handL! + handR!) * 0.5;
      speed = (speed + turn * SWING) / dt;
      [pose.footL, pose.footR].forEach((foot, side) => {
        if (foot[1] >= DOWN || last[4 + side]![1] < DOWN) return;
        audio.step();
        landed(foot);
      });
    }
    limbs.forEach((limb, i) => vec3.copy(last[i]!, pose[limb]));
    vec3.copy(place, now);
    heard = true;
    return speed;
  };
}
