// The record's sound: the score played once into a buffer, then dragged under a needle, forwards
// and backwards

import { FASTEST } from './deck.ts';
import { chordAt, EIGHTHS, hits, notes, TURN_SECONDS, TURNS } from './score.ts';

const RATE = 32_000;
const EIGHTH = TURN_SECONDS / EIGHTHS;
const SECONDS = TURNS * TURN_SECONDS;
/** Seconds a groove's last notes ring into the next one. */
const TAIL = 1.5;
/** Seconds the sound may stray from the needle before it is set down again. */
const STRAY = 0.09;
const FADE = 0.012;

/** Plays one groove of the score, and what of it rings on. */
async function press(groove: number): Promise<Float32Array> {
  const studio = new OfflineAudioContext(1, (TURN_SECONDS + TAIL) * RATE, RATE);
  const first = groove * EIGHTHS;
  const here = ({ at }: { readonly at: number }) => at >= first && at < first + EIGHTHS;
  /** Seconds into the groove of an eighth. The needle is on top of its hill halfway through it. */
  const timeOf = (at: number) => (at - first + 0.5) * EIGHTH;
  const glue = studio.createDynamicsCompressor();
  glue.threshold.value = -16;
  glue.connect(studio.destination);

  const voice = (
    type: OscillatorType,
    pitch: number,
    at: number,
    { attack = 0.006, length = 0.4, level = 0.2, bend = 0 },
  ) => {
    const tone = studio.createOscillator();
    const loud = studio.createGain();
    tone.type = type;
    tone.frequency.setValueAtTime(pitch * (1 + bend), at);
    if (bend) tone.frequency.exponentialRampToValueAtTime(pitch, at + 0.07);
    loud.gain.setValueAtTime(0, at);
    loud.gain.linearRampToValueAtTime(level, at + attack);
    loud.gain.setTargetAtTime(0, at + attack, length / 3);
    tone.connect(loud).connect(glue);
    tone.start(at);
    tone.stop(at + attack + length * 2);
  };

  for (const { at, length, pitch } of notes.filter(here)) {
    const time = timeOf(at);
    const rings = Math.max(0.5, length * EIGHTH * 1.1);
    voice('sine', pitch, time, { length: rings, level: 0.2 });
    voice('triangle', pitch * 2, time, { length: rings * 0.35, level: 0.05 });
    voice('sine', pitch * 4, time, { length: 0.1, level: 0.035 });
    // Overtones give a scratching hand something to tear
    voice('sawtooth', pitch, time, { attack: 0.004, length: rings * 0.5, level: 0.03 });
  }
  for (let bar = first; bar < first + EIGHTHS; bar += 8) {
    const time = timeOf(bar);
    const [bass, ...rest] = chordAt(bar);
    for (const pitch of rest)
      voice('sine', pitch, time, { attack: 0.12, length: EIGHTH * 7, level: 0.045 });
    voice('triangle', bass, time, { attack: 0.02, length: EIGHTH * 3, level: 0.2 });
    voice('triangle', bass, time + EIGHTH * 5, { attack: 0.02, length: EIGHTH * 2, level: 0.14 });
  }

  // One second of noise for the snare
  const noise = studio.createBuffer(1, RATE, RATE);
  const grain = noise.getChannelData(0);
  for (let i = 0; i < grain.length; i++) grain[i] = Math.random() * 2 - 1;
  for (const { at, drum } of hits.filter(here)) {
    const time = timeOf(at);
    if (drum === 'kick') {
      voice('sine', 48, time, { attack: 0.003, length: 0.22, level: 0.55, bend: 1.8 });
      continue;
    }
    const brush = studio.createBufferSource();
    const band = studio.createBiquadFilter();
    const loud = studio.createGain();
    brush.buffer = noise;
    band.type = 'bandpass';
    band.frequency.value = 2400;
    band.Q.value = 0.6;
    loud.gain.setValueAtTime(0, time);
    loud.gain.linearRampToValueAtTime(0.13, time + 0.004);
    loud.gain.setTargetAtTime(0, time + 0.004, 0.05);
    brush.connect(band).connect(loud).connect(glue);
    brush.start(time, Math.random() * 0.5, 0.4);
  }
  const pressed = (await studio.startRendering()).getChannelData(0);
  // The groove's own hiss, and dust
  for (let i = 0; i < TURN_SECONDS * RATE; i++) pressed[i]! += (Math.random() * 2 - 1) * 0.009;
  for (let k = 0; k < TURN_SECONDS * 7; k++) {
    const at = Math.floor(Math.random() * TURN_SECONDS * RATE);
    const loud = Math.random() ** 3 * 0.12;
    for (let i = 0; i < 40; i++) pressed[at + i]! += (Math.random() * 2 - 1) * loud * (1 - i / 40);
  }
  return pressed;
}

export interface Needle {
  /**
   * Starts the sound `turns` into the side, from a gesture, or wakes it if the browser held it.
   * Does nothing where there is no Web Audio.
   */
  start(turns: number): void;
  /** Follows the needle: turns into the side, and turns a second as a share of speed 1. */
  follow(turns: number, pace: number, on: boolean): void;
  readonly started: boolean;
  destroy(): void;
}

export function createNeedle(): Needle {
  let context: AudioContext | undefined;
  let master: GainNode | undefined;
  let sides: { ahead: AudioBuffer; back: AudioBuffer } | undefined;
  let playing: { source: AudioBufferSourceNode; loud: GainNode; back: boolean } | undefined;
  /** Seconds into the side the sound is at, as of `since` on the context's clock. */
  let heard = 0;
  let since = 0;
  let rate = 0;
  /** The groove under the needle, the ones pressed so far, and those when the sound was set down. */
  let under = 0;
  const ready = Array.from({ length: TURNS }, () => false);
  let known: readonly boolean[] = ready;

  /** Presses the side a groove at a time, the one under the needle first. */
  const cut = async (made: AudioContext) => {
    const length = SECONDS * RATE;
    const ahead = made.createBuffer(1, length, RATE);
    const back = made.createBuffer(1, length, RATE);
    sides = { ahead, back };
    /** Adds samples from `from` on to both directions, over what the groove before left there. */
    const add = (samples: Float32Array, from: number) => {
      const part = new Float32Array(samples.length);
      ahead.copyFromChannel(part, 0, from);
      for (let i = 0; i < part.length; i++) part[i]! += samples[i]!;
      ahead.copyToChannel(part, 0, from);
      back.copyToChannel(part.toReversed(), 0, length - from - part.length);
    };
    while (ready.includes(false)) {
      let groove = under;
      while (ready[groove]) groove = (groove + 1) % TURNS;
      const pressed = await press(groove);
      if (made.state === 'closed') return;
      const from = groove * TURN_SECONDS * RATE;
      add(pressed.subarray(0, length - from), from);
      if (from + pressed.length > length) add(pressed.subarray(length - from), 0);
      ready[groove] = true;
    }
  };

  const stop = () => {
    if (!playing || !context) return;
    playing.loud.gain.setTargetAtTime(0, context.currentTime, FADE / 3);
    playing.source.stop(context.currentTime + FADE * 2);
    playing = undefined;
  };

  const set = (at: number, back: boolean) => {
    if (!context || !master || !sides) return;
    stop();
    const source = context.createBufferSource();
    const loud = context.createGain();
    source.buffer = back ? sides.back : sides.ahead;
    source.loop = true;
    loud.gain.setValueAtTime(0, context.currentTime);
    loud.gain.setTargetAtTime(1, context.currentTime, FADE / 3);
    source.connect(loud).connect(master);
    source.start(0, Math.min(SECONDS - 0.01, Math.max(0, back ? SECONDS - at : at)));
    playing = { source, loud, back };
    known = [...ready];
    heard = at;
    since = context.currentTime;
  };

  return {
    get started() {
      return context !== undefined;
    },

    start(turns) {
      if (context?.state === 'suspended') void context.resume();
      if (
        context ||
        typeof AudioContext === 'undefined' ||
        typeof OfflineAudioContext === 'undefined'
      )
        return;
      const made = new AudioContext();
      context = made;
      master = made.createGain();
      master.gain.value = 0;
      const limiter = made.createDynamicsCompressor();
      limiter.threshold.value = -8;
      limiter.ratio.value = 12;
      master.connect(limiter).connect(made.destination);
      void made.resume();
      under = Math.floor(turns);
      void cut(made);
    },

    follow(turns, pace, on) {
      under = Math.floor(turns);
      if (context?.state !== 'running' || !master || !ready.includes(true)) return;
      const now = context.currentTime;
      heard += (now - since) * rate;
      since = now;
      const at = turns * TURN_SECONDS;
      const speed = Math.abs(pace);
      const back = pace < 0;
      master.gain.setTargetAtTime(on ? 0.8 * Math.min(1, speed * 4) : 0, now, 0.012);

      if (speed < 0.01) {
        stop();
        rate = 0;
        return;
      }
      const stray = at - heard;
      // A buffer plays as it was when it was set down, so grooves pressed since need another
      const stale = ready[under] && !known[under];
      if (
        !playing ||
        stale ||
        playing.back !== back ||
        Math.abs(stray) > STRAY * Math.max(1, speed)
      )
        set(at, back);
      // Leans towards the needle, so small errors heal without a click
      const fix = Math.max(-0.08, Math.min(0.08, (at - heard) * (back ? -2 : 2)));
      const wanted = Math.min(FASTEST, speed * (1 + fix));
      playing?.source.playbackRate.setTargetAtTime(wanted, now, 0.008);
      rate = back ? -wanted : wanted;
    },

    destroy() {
      stop();
      void context?.close();
      context = undefined;
    },
  };
}
