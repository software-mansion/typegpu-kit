// Mum, synthesized: a buzz through three formants that follows the score, so it hums the tune of
// what she says; and the water, which is as loud as it runs. Silent until a hand touches the scene.

import { soundingAt, VOWELS } from './voice.ts';

/** Her resting pitch in hertz, and the seconds in which her mouth moves. */
const REST = 196;
const GLIDE = 0.022;
/** Seconds without a frame after which all goes quiet. */
const PATIENCE = 0.25;

interface Heard {
  /** The playhead, a share of the message, and whether she is speaking there. */
  readonly share: number;
  readonly speaking: boolean;
  readonly fast: boolean;
  /** How hard the water runs and the rain falls, 0 to 1. */
  readonly water: number;
  readonly rain: number;
  /** How fast the rock moves, 0 to 1. */
  readonly rumble: number;
}

export function createAudio() {
  let context: AudioContext | undefined;
  let play: ((heard: Heard) => void) | undefined;
  let plink: (() => void) | undefined;
  let crack: (() => void) | undefined;
  let master: GainNode | undefined;
  let on = true;
  let closed = false;

  const build = (made: AudioContext) => {
    const gain = (to: AudioNode, value = 0) => {
      const node = made.createGain();
      node.gain.value = value;
      node.connect(to);
      return node;
    };
    const filter = (to: AudioNode, type: BiquadFilterType, frequency: number, q = 0.7) => {
      const node = made.createBiquadFilter();
      node.type = type;
      node.frequency.value = frequency;
      node.Q.value = q;
      node.connect(to);
      return node;
    };
    const limit = made.createDynamicsCompressor();
    limit.threshold.value = -14;
    limit.ratio.value = 12;
    limit.connect(made.destination);
    const out = gain(limit, on ? 0.7 : 0);
    master = out;

    // Three seconds of noise, looped, for breath, water, rain and stone
    const noise = made.createBuffer(1, made.sampleRate * 3, made.sampleRate);
    const samples = noise.getChannelData(0);
    for (let i = 0; i < samples.length; i++) samples[i] = Math.random() * 2 - 1;
    const source = made.createBufferSource();
    source.buffer = noise;
    source.loop = true;
    source.start();

    // A phone's small speaker, then her voice through it
    const phone = filter(out, 'highpass', 190);
    const voice = gain(phone);
    const buzz = made.createOscillator();
    buzz.type = 'sawtooth';
    buzz.frequency.value = REST;
    const wobble = made.createOscillator();
    wobble.frequency.value = 5.3;
    const depth = made.createGain();
    depth.gain.value = 2.6;
    wobble.connect(depth).connect(buzz.frequency);
    const formants = [
      { q: 7, level: 1.1 },
      { q: 10, level: 0.75 },
      { q: 11, level: 0.3 },
    ].map(({ q, level }) => {
      const band = filter(gain(voice, level), 'bandpass', 500, q);
      buzz.connect(band);
      return band;
    });
    buzz.start();
    wobble.start();
    const breath = gain(phone);
    source.connect(filter(breath, 'bandpass', 3600, 0.8));

    const stream = gain(out);
    const body = filter(stream, 'lowpass', 500);
    source.connect(body);
    const patter = gain(out);
    source.connect(filter(patter, 'highpass', 4200));
    const stone = gain(out);
    source.connect(filter(stone, 'lowpass', 95));
    // What a phone's speaker can play of falling rock
    source.connect(filter(gain(stone, 0.22), 'bandpass', 260, 1.2));
    const sky = gain(out);
    source.connect(filter(sky, 'lowpass', 240));
    crack = () => {
      const now = made.currentTime;
      sky.gain.cancelScheduledValues(now);
      sky.gain.setTargetAtTime(1.3, now, 0.012);
      sky.gain.setTargetAtTime(0, now + 0.07, 0.32);
    };

    play = (heard) => {
      const now = made.currentTime;
      const ease = (param: AudioParam, value: number, time: number) =>
        param.setTargetAtTime(value, now, time);
      // A host that pauses the scene stops calling: whatever sounds then dies away by itself
      const sound = (param: AudioParam, value: number, time: number) => {
        param.cancelScheduledValues(now);
        ease(param, value, time);
        param.setTargetAtTime(0, now + PATIENCE, 0.06);
      };
      const syllable = heard.speaking ? soundingAt(heard.share) : undefined;
      if (syllable) {
        const t = (heard.share - syllable.at) / syllable.long;
        const [from, to] = syllable.pitch;
        const semitones = from + (to - from) * t + (heard.fast ? 2.5 : 0);
        ease(buzz.frequency, REST * 2 ** (semitones / 12), GLIDE);
        VOWELS[syllable.vowel].forEach((hertz, i) =>
          ease(formants[i]!.frequency, hertz * 1.08, GLIDE),
        );
        const early = Math.max(1 - t * 5, 0);
        sound(breath.gain, (syllable.breath ?? 0) * early * 0.3, 0.012);
        sound(voice.gain, (0.25 + syllable.loud * 0.75) * (1 - early * 0.6) * 0.8, 0.018);
      } else {
        sound(breath.gain, 0, 0.02);
        sound(voice.gain, 0, 0.03);
      }
      sound(stream.gain, heard.water * 0.32, 0.25);
      ease(body.frequency, 380 + heard.water * 900, 0.25);
      sound(patter.gain, heard.rain * 0.035, 0.1);
      sound(stone.gain, heard.rumble * 1.5, 0.08);
    };
    plink = () => {
      const now = made.currentTime;
      const level = gain(out);
      const tone = made.createOscillator();
      tone.frequency.setValueAtTime(620, now);
      tone.frequency.exponentialRampToValueAtTime(1500, now + 0.09);
      level.gain.setValueAtTime(0.0001, now);
      level.gain.exponentialRampToValueAtTime(0.5, now + 0.008);
      level.gain.exponentialRampToValueAtTime(0.0001, now + 0.5);
      tone.connect(level);
      tone.start(now);
      tone.stop(now + 0.55);
      tone.addEventListener('ended', () => level.disconnect());
    };
  };

  return {
    /** Starts the sound, from a press or a drag, where there is any. */
    wake() {
      if (closed || typeof AudioContext === 'undefined') return;
      // A device without a working output stays silent, and playable
      if (!context) {
        try {
          context = new AudioContext();
          build(context);
        } catch {
          return;
        }
      }
      if (context.state !== 'running') context.resume().catch(() => {});
    },
    set(sound: boolean) {
      on = sound;
      if (context) master?.gain.setTargetAtTime(on ? 0.7 : 0, context.currentTime, 0.05);
    },
    hear(heard: Heard) {
      play?.(heard);
    },
    thunder() {
      crack?.();
    },
    drop() {
      plink?.();
    },
    destroy() {
      closed = true;
      context?.close().catch(() => {});
      context = undefined;
      play = undefined;
      plink = undefined;
      crack = undefined;
    },
  };
}

export type Audio = ReturnType<typeof createAudio>;
