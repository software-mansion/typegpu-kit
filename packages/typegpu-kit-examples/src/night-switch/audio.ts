// The town's sounds, made from oscillators and noise: the ball rolling, the clunk of the latch,
// birds by day and crickets by night. Silent where there is no Web Audio

/** Loudness of the whole, and seconds a change of the `sound` setting fades over. */
const LEVEL = 0.55;
const FADE = 0.08;
/** Seconds between birdsongs and between a cricket's chirps, at least and at most. */
const SONG = [0.7, 2.6] as const;
const CHIRP = [0.62, 1.05] as const;

const between = ([least, most]: readonly [number, number]) =>
  least + Math.random() * (most - least);

interface Tone {
  readonly from: number;
  readonly to: number;
  readonly length: number;
  readonly level: number;
  readonly delay?: number;
  readonly type?: OscillatorType;
  readonly attack?: number;
  readonly pan?: number;
}

function open() {
  const context = new AudioContext();
  const master = context.createGain();
  master.gain.value = 0;
  const limiter = context.createDynamicsCompressor();
  limiter.threshold.value = -14;
  limiter.ratio.value = 12;
  limiter.attack.value = 0.002;
  limiter.release.value = 0.2;
  master.connect(limiter).connect(context.destination);

  const noise = context.createBuffer(1, context.sampleRate * 2, context.sampleRate);
  const samples = noise.getChannelData(0);
  for (let i = 0; i < samples.length; i++) samples[i] = Math.random() * 2 - 1;

  /** One note that glides, with a soft start and a decay to nothing. */
  const tone = (note: Tone) => {
    const { from, to, length, level, delay = 0, type = 'sine', attack = 0.004, pan = 0 } = note;
    const start = context.currentTime + delay;
    const voice = context.createOscillator();
    voice.type = type;
    voice.frequency.setValueAtTime(from, start);
    voice.frequency.exponentialRampToValueAtTime(to, start + length);
    const gain = context.createGain();
    gain.gain.setValueAtTime(0.0001, start);
    gain.gain.exponentialRampToValueAtTime(level, start + attack);
    gain.gain.exponentialRampToValueAtTime(0.0001, start + length);
    const side = context.createStereoPanner();
    side.pan.value = pan;
    voice.connect(gain).connect(side).connect(master);
    voice.start(start);
    voice.stop(start + length + 0.02);
  };

  /** Filtered noise that rises over `attack` and falls away, its filter gliding. */
  const hush = (from: number, to: number, attack: number, length: number, level: number) => {
    const start = context.currentTime;
    const source = context.createBufferSource();
    source.buffer = noise;
    const filter = context.createBiquadFilter();
    filter.type = 'lowpass';
    filter.frequency.setValueAtTime(from, start);
    filter.frequency.exponentialRampToValueAtTime(to, start + length);
    const gain = context.createGain();
    gain.gain.setValueAtTime(0.0001, start);
    gain.gain.exponentialRampToValueAtTime(level, start + attack);
    gain.gain.exponentialRampToValueAtTime(0.0001, start + length);
    source.connect(filter).connect(gain).connect(master);
    source.start(start);
    source.stop(start + length + 0.02);
  };

  // The ball's rumble, always running and mostly silent
  const rumble = context.createBufferSource();
  rumble.buffer = noise;
  rumble.loop = true;
  const depth = context.createBiquadFilter();
  depth.type = 'lowpass';
  depth.frequency.value = 90;
  const rolling = context.createGain();
  rolling.gain.value = 0;
  rumble.connect(depth).connect(rolling).connect(master);
  rumble.start();

  return { context, master, tone, hush, depth, rolling };
}

const bird = (tone: (note: Tone) => void) => {
  const pitch = 2300 + Math.random() * 1500;
  const pan = Math.random() * 1.6 - 0.8;
  const notes = 2 + Math.floor(Math.random() * 4);
  for (let i = 0; i < notes; i++) {
    const up = Math.random() < 0.5 ? 1.22 : 0.8;
    tone({
      from: pitch * (1 + i * 0.05),
      to: pitch * up,
      length: 0.09 + Math.random() * 0.05,
      level: 0.045,
      delay: i * 0.115,
      attack: 0.015,
      pan,
    });
  }
};

const cricket = (tone: (note: Tone) => void) => {
  const pitch = Math.random() < 0.6 ? 4150 : 4480;
  const pan = pitch > 4200 ? 0.6 : -0.5;
  for (let i = 0; i < 3; i++) {
    const note = { length: 0.04, level: 0.028, delay: i * 0.052, attack: 0.01, pan };
    tone({ from: pitch, to: pitch * 0.985, ...note });
  }
};

export type Audio = ReturnType<typeof createAudio>;

/** Sounds that `wake` allows, on the first touch, while `on` returns true. */
export function createAudio(on: () => boolean) {
  let live: ReturnType<typeof open> | undefined;
  /** Seconds until the next bird or cricket. */
  let next = 0.8;

  return {
    /** Starts the sound, which browsers allow only from a click, or from the end of a touch. */
    wake() {
      if (typeof AudioContext === 'undefined') return;
      try {
        live ??= open();
      } catch {
        // A browser out of audio contexts leaves the switch silent
        return;
      }
      if (live.context.state === 'suspended') live.context.resume().catch(() => {});
    },

    /** The ball hits a stop: a thump and the latch's iron, then air rushing over the land. */
    clunk(strength: number, night: boolean, latched: boolean) {
      if (!live || live.context.state !== 'running' || !on()) return;
      const { tone, hush } = live;
      const pan = night ? 0.25 : -0.25;
      const hit = Math.max(0.05, strength);
      tone({ from: 104, to: 36, length: 0.55, level: 0.85 * hit, pan });
      tone({ from: 210, to: 88, length: 0.14, level: 0.4 * hit, type: 'triangle', pan });
      hush(1500, 160, 0.003, 0.12, 0.5 * hit);
      if (!latched) return;
      for (const [k, pitch] of [412, 667, 1093, 1571].entries()) {
        const length = 0.34 - k * 0.055;
        tone({ from: pitch, to: pitch * 0.992, length, level: 0.075 * hit, delay: 0.028, pan });
      }
      hush(night ? 900 : 380, night ? 130 : 1300, 0.32, 1.7, 0.14);
      next = 1.5;
    },

    /** The pointer's click. */
    click() {
      if (!live || live.context.state !== 'running' || !on()) return;
      live.tone({ from: 2600, to: 1500, length: 0.03, level: 0.12, pan: 0.25 });
      live.tone({ from: 1900, to: 1200, length: 0.025, level: 0.08, delay: 0.085, pan: 0.25 });
    },

    /** Follows the ball's speed, and lets birds or crickets have their turn. */
    update(dt: number, speed: number, night: boolean) {
      // Before a touch allows sound, events would pile up at the time it starts
      if (!live || live.context.state !== 'running') return;
      const { context, master, rolling, depth, tone } = live;
      const now = context.currentTime;
      master.gain.setTargetAtTime(on() ? LEVEL : 0, now, FADE);
      rolling.gain.cancelScheduledValues(now);
      rolling.gain.setTargetAtTime(Math.min(0.9, speed * 0.75), now, 0.04);
      // Dies away by itself when frames stop
      rolling.gain.setTargetAtTime(0, now + 0.2, 0.05);
      depth.frequency.setTargetAtTime(70 + Math.min(3, speed) * 75, now, 0.05);
      next -= dt;
      if (next > 0) return;
      next = between(night ? CHIRP : SONG);
      if (!on()) return;
      if (night) cricket(tone);
      else bird(tone);
    },

    destroy() {
      void live?.context.close();
      live = undefined;
    },
  };
}
