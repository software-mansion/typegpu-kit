import type { Cue } from './story.ts';

const LOUD = 0.5;
/** The two bells, in hertz, and the overtones a struck bell rings with: ratio, share, seconds. */
const BELLS = [1480, 1865] as const;
const PARTIALS = [
  [1, 1, 0.34],
  [2.32, 0.5, 0.2],
  [4.1, 0.24, 0.09],
] as const;
/** Seconds between strikes of the hammer, and between snores. */
const STRIKE = 0.062;
const SNORE = 3.1;

/** The bedroom's sound, made on the spot: bells, snores, rustling cotton and the sleeper's grunts. */
export function createAudio() {
  let context: AudioContext | undefined;
  let master: GainNode | undefined;
  let noise: AudioBuffer | undefined;
  /** The cotton's rustle, which runs all the time and follows how fast the duvet moves. */
  let rustle: GainNode | undefined;
  /** When the next strike and the next snore sound. */
  let strike = 0;
  let snore = 0;
  let side = 0;

  const tone = (
    type: OscillatorType,
    when: number,
    length: number,
    loud: number,
    from: number,
    to: number,
  ) => {
    const source = context!.createOscillator();
    const gain = context!.createGain();
    source.type = type;
    source.frequency.setValueAtTime(from, when);
    source.frequency.exponentialRampToValueAtTime(to, when + length);
    gain.gain.setValueAtTime(0, when);
    gain.gain.linearRampToValueAtTime(loud, when + Math.min(0.03, length * 0.2));
    gain.gain.exponentialRampToValueAtTime(0.0001, when + length);
    source.connect(gain);
    source.start(when);
    source.stop(when + length);
    return gain;
  };

  const hiss = (when: number, length: number, loud: number, from: number, to: number, q = 1) => {
    const source = context!.createBufferSource();
    const filter = context!.createBiquadFilter();
    const gain = context!.createGain();
    source.buffer = noise!;
    source.loop = true;
    filter.type = 'bandpass';
    filter.Q.value = q;
    filter.frequency.setValueAtTime(from, when);
    filter.frequency.exponentialRampToValueAtTime(to, when + length);
    gain.gain.setValueAtTime(0, when);
    gain.gain.linearRampToValueAtTime(loud, when + length * 0.4);
    gain.gain.linearRampToValueAtTime(0, when + length);
    source.connect(filter).connect(gain).connect(master!);
    source.start(when, Math.random());
    source.stop(when + length);
  };

  /** A voice under the duvet: a buzz through a mouth that opens and closes. */
  const voice = (when: number, length: number, loud: number, from: number, to: number) => {
    const mouth = context!.createBiquadFilter();
    mouth.type = 'bandpass';
    mouth.Q.value = 3;
    mouth.frequency.setValueAtTime(420, when);
    mouth.frequency.linearRampToValueAtTime(900, when + length * 0.35);
    mouth.frequency.linearRampToValueAtTime(380, when + length);
    tone('sawtooth', when, length, loud, from, to).connect(mouth).connect(master!);
  };

  const ready = () => context !== undefined && context.state === 'running';

  const cues: Record<Cue, (now: number) => void> = {
    grab: (now) => hiss(now, 0.22, 0.3, 900, 2600),
    heave: (now) => {
      voice(now, 0.34, 0.5, 150, 118);
      hiss(now, 0.3, 0.35, 700, 1900);
    },
    free: (now) => {
      hiss(now, 0.75, 0.9, 420, 3200, 0.7);
      tone('sine', now, 0.4, 0.3, 190, 620).connect(master!);
    },
    gasp: (now) => {
      hiss(now, 0.36, 0.4, 900, 2400, 3);
      voice(now + 0.03, 0.3, 0.35, 210, 420);
    },
    slap: (now) => {
      hiss(now, 0.09, 1, 1800, 500);
      tone('sine', now, 0.16, 0.7, 170, 62).connect(master!);
    },
    haul: (now) => {
      hiss(now, 0.95, 0.75, 2600, 460, 0.7);
      voice(now + 0.1, 0.5, 0.3, 130, 95);
    },
    snooze: (now) => {
      tone('sine', now, 0.22, 0.25, 660, 520).connect(master!);
      voice(now + 0.2, 0.6, 0.35, 140, 90);
    },
    dodge: (now) => {
      hiss(now, 0.2, 0.4, 700, 2200);
      voice(now + 0.05, 0.22, 0.4, 230, 170);
    },
  };

  return {
    /** Starts the sound, from a press or a drag, where there is any. */
    wake() {
      if (typeof AudioContext === 'undefined') return;
      if (!context) {
        context = new AudioContext();
        const limiter = context.createDynamicsCompressor();
        limiter.threshold.value = -14;
        limiter.ratio.value = 12;
        master = context.createGain();
        master.gain.value = LOUD;
        master.connect(limiter).connect(context.destination);
        noise = context.createBuffer(1, context.sampleRate * 2, context.sampleRate);
        const samples = noise.getChannelData(0);
        for (let i = 0; i < samples.length; i++) samples[i] = Math.random() * 2 - 1;
        const cotton = context.createBufferSource();
        const filter = context.createBiquadFilter();
        cotton.buffer = noise;
        cotton.loop = true;
        filter.type = 'bandpass';
        filter.frequency.value = 1500;
        filter.Q.value = 0.6;
        rustle = context.createGain();
        rustle.gain.value = 0;
        cotton.connect(filter).connect(rustle).connect(master);
        cotton.start();
      }
      if (context.state === 'suspended') void context.resume();
    },

    cue(cue: Cue) {
      if (ready()) cues[cue](context!.currentTime);
    },

    /**
     * Follows a frame: the bells while it is `ringing`, as if from under the duvet by how much it
     * `covers` them, snores while the sleeper is `asleep`, and cotton that rubs at `speed` metres a second.
     */
    follow(on: boolean, ringing: boolean, asleep: boolean, covers: number, speed: number) {
      if (!ready()) return;
      const now = context!.currentTime;
      master!.gain.setTargetAtTime(on ? LOUD : 0, now, 0.03);
      rustle!.gain.setTargetAtTime(Math.min(0.3, speed * 0.09), now, 0.04);
      if (ringing) {
        snore = now + 0.9;
        // A frame schedules the strikes up to the next one or two
        strike = Math.max(strike, now);
        while (strike < now + 0.05) {
          side = 1 - side;
          for (const [ratio, share, length] of PARTIALS) {
            const pitch = BELLS[side] * ratio;
            const muffled = 0.16 * share * (1 - covers * (0.45 + 0.13 * ratio));
            if (muffled > 0) tone('sine', strike, length, muffled, pitch, pitch).connect(master!);
          }
          strike += STRIKE;
        }
      } else if (asleep && now > snore) {
        snore = now + SNORE;
        // In through the nose, in flutters, and out as a whistle
        for (let k = 0; k < 13; k++) hiss(now + k * 0.075, 0.07, 0.12 + k * 0.014, 260, 340, 4);
        hiss(now + 1.35, 1, 0.1, 1300, 700, 9);
      }
    },

    destroy() {
      void context?.close();
      context = undefined;
    },
  };
}
