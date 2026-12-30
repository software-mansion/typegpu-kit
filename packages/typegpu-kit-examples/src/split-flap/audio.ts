/** Most single clacks started a second. Denser clatter comes from the bed. */
const SINGLES = 150;
/** Seconds of the bed's loop, and the clacks a second mixed into it. */
const BED = 2;
const DENSITY = 1000;
/** Falls a second at which the bed is at full level. */
const ROAR = 42_000;
const VARIANTS = 12;

export type Sound = ReturnType<typeof createSound>;

/** Fills `into` with one flap's clack: a slap of plastic and a knock behind it. */
function clack(into: Float32Array, rate: number) {
  const pitch = 1500 + Math.random() * 1700;
  const knock = 260 + Math.random() * 160;
  let held = 0;
  for (let i = 0; i < into.length; i++) {
    const t = i / rate;
    const attack = Math.min(t / 0.0006, 1);
    const white = Math.random() * 2 - 1;
    held += (white - held) * 0.55;
    const slap = (white - held) * Math.exp(-t / 0.0022) * 0.8;
    const ring = Math.sin(t * pitch * Math.PI * 2) * Math.exp(-t / 0.0045) * 0.35;
    const low = Math.sin(t * knock * Math.PI * 2) * Math.exp(-t / 0.009) * 0.4;
    into[i] = (slap + ring + low) * attack;
  }
}

function open(context: AudioContext) {
  const rate = context.sampleRate;
  const buffer = (seconds: number, channels: number, fill: (data: Float32Array) => void) => {
    const made = context.createBuffer(channels, Math.floor(rate * seconds), rate);
    for (let c = 0; c < channels; c++) fill(made.getChannelData(c));
    return made;
  };
  const clacks = Array.from({ length: VARIANTS }, () =>
    buffer(0.035, 1, (data) => clack(data, rate)),
  );
  const heard = clacks.map((one) => one.getChannelData(0));
  const roar = buffer(BED, 2, (data) => {
    for (let k = 0; k < BED * DENSITY; k++) {
      const one = heard[k % VARIANTS]!;
      const start = Math.floor(Math.random() * data.length);
      const loud = 0.05 + 0.13 * Math.random() ** 2;
      for (let i = 0; i < one.length; i++) {
        const at = (start + i) % data.length;
        data[at] = data[at]! + one[i]! * loud;
      }
    }
  });
  // A stone hall: noise that dies away over two seconds and loses its top first
  const hall = buffer(2.2, 2, (data) => {
    let dull = 0;
    for (let i = 0; i < data.length; i++) {
      const t = i / data.length;
      dull += (Math.random() * 2 - 1 - dull) * (0.6 - 0.5 * t);
      data[i] = dull * (1 - t) ** 3.2 * Math.min(i / (rate * 0.012), 1);
    }
  });

  const master = context.createGain();
  const limiter = context.createDynamicsCompressor();
  limiter.threshold.value = -14;
  limiter.ratio.value = 12;
  limiter.attack.value = 0.002;
  limiter.release.value = 0.12;
  master.connect(limiter).connect(context.destination);
  const reverb = context.createConvolver();
  reverb.buffer = hall;
  const wet = context.createGain();
  wet.gain.value = 0.35;
  reverb.connect(wet).connect(master);
  const dry = context.createGain();
  dry.connect(master);
  dry.connect(reverb);

  const bed = context.createBufferSource();
  bed.buffer = roar;
  bed.loop = true;
  const level = context.createGain();
  level.gain.value = 0;
  const side = context.createStereoPanner();
  bed.connect(level).connect(side).connect(dry);
  bed.start();
  return { context, master, dry, clacks, level, side };
}

/**
 * The board's clatter: single clacks while a few flaps fall, over a bed of thousands whose level
 * follows how many do. Silent until the first touch wakes it, and where there is no Web Audio.
 */
export function createSound() {
  let on: ReturnType<typeof open> | undefined;
  let muted = false;

  return {
    /** Whether there is anyone to hear it. */
    get listening() {
      return on !== undefined && !muted;
    },

    set muted(value: boolean) {
      muted = value;
      if (!value && on?.context.state === 'suspended') void on.context.resume();
      on?.master.gain.setTargetAtTime(value ? 0 : 0.8, on.context.currentTime, 0.03);
    },

    /** Starts the sound, from a touch, as browsers require. */
    wake() {
      if (muted || typeof AudioContext === 'undefined') return;
      if (!on) {
        on = open(new AudioContext());
        on.master.gain.value = 0.8;
      }
      if (on.context.state === 'suspended') void on.context.resume();
    },

    /** Plays the falls of the last `seconds`, `pan` from the left, -1, to the right, 1. */
    hear(falls: number, seconds: number, pan: number) {
      if (!on || muted) return;
      const { context, clacks, dry, level, side } = on;
      const now = context.currentTime;
      const rate = falls / seconds;
      level.gain.setTargetAtTime(Math.min(Math.sqrt(rate / ROAR), 1.2) * 0.9, now, 0.04);
      side.pan.setTargetAtTime(Math.max(-0.7, Math.min(0.7, pan * 0.8)), now, 0.1);
      const singles = Math.min(falls, Math.ceil(SINGLES * seconds));
      for (let k = 0; k < singles; k++) {
        const source = context.createBufferSource();
        source.buffer = clacks[Math.floor(Math.random() * VARIANTS)]!;
        source.playbackRate.value = 0.8 + Math.random() * 0.45;
        const gain = context.createGain();
        gain.gain.value = (0.05 + 0.16 * Math.random() ** 2) / Math.sqrt(1 + rate / 900);
        const place = context.createStereoPanner();
        place.pan.value = Math.max(-1, Math.min(1, pan + (Math.random() - 0.5) * 0.8));
        source.connect(gain).connect(place).connect(dry);
        source.start(now + Math.random() * seconds);
      }
    },

    /** The hall's two soft notes before a call, rising for a departure. */
    call(rising: boolean) {
      if (!on || muted) return;
      const { context, dry } = on;
      const notes = rising ? [523.25, 659.25] : [659.25, 523.25];
      for (const [k, note] of notes.entries()) {
        const start = context.currentTime + 0.02 + k * 0.34;
        const gain = context.createGain();
        gain.gain.setValueAtTime(0, start);
        gain.gain.linearRampToValueAtTime(0.07, start + 0.02);
        gain.gain.exponentialRampToValueAtTime(0.0004, start + 1.5);
        const tone = context.createOscillator();
        tone.frequency.value = note;
        tone.connect(gain).connect(dry);
        tone.start(start);
        tone.stop(start + 1.6);
      }
    },

    destroy() {
      void on?.context.close();
      on = undefined;
    },
  };
}
