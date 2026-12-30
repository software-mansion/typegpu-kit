// Sound for the hand that spins the planet: air that rushes with the days, and a bell at each
// sunrise. Made on the first touch, and nothing where there is no Web Audio, as in Node

/** Bell notes in hertz, a pentatonic that climbs while days fly past. */
const NOTES = [293.66, 329.63, 392, 440, 523.25, 587.33, 659.25, 783.99, 880, 1046.5];
/** Partials of a bell against its note, and how loud each is. */
const PARTIALS = [
  [1, 1],
  [2.76, 0.28],
  [5.4, 0.08],
] as const;
const LOUDEST = 0.5;
/** Seconds between two bells at least, so that fast days ripple rather than buzz. */
const APART = 0.07;

function open(context: AudioContext) {
  const limiter = context.createDynamicsCompressor();
  limiter.threshold.value = -14;
  limiter.ratio.value = 12;
  const master = context.createGain();
  master.gain.value = LOUDEST;
  master.connect(limiter).connect(context.destination);

  // Two seconds of noise, looped through a band that opens with speed
  const length = context.sampleRate * 2;
  const noise = context.createBuffer(1, length, context.sampleRate);
  const samples = noise.getChannelData(0);
  for (let i = 0; i < length; i++) samples[i] = Math.random() * 2 - 1;
  const wind = context.createBufferSource();
  wind.buffer = noise;
  wind.loop = true;
  const band = context.createBiquadFilter();
  band.type = 'bandpass';
  band.frequency.value = 200;
  band.Q.value = 0.8;
  const air = context.createGain();
  air.gain.value = 0;
  wind.connect(band).connect(air).connect(master);
  wind.start();
  return { context, master, band, air };
}

export function createAudio() {
  let made: ReturnType<typeof open> | undefined;
  let rang = 0;
  let note = 0;
  /** When the planet last moved. */
  let quiet = 0;

  return {
    /** Starts the sound, from a touch. */
    wake() {
      if (typeof AudioContext === 'undefined') return;
      made ??= open(new AudioContext());
      quiet = made.context.currentTime;
      if (made.context.state === 'suspended') void made.context.resume();
    },
    /** Follows the planet's spin in radians a second, and rings when a day begins. */
    update(speed: number, dawns: boolean, on: boolean) {
      if (!made) return;
      const { context, master, band, air } = made;
      const now = context.currentTime;
      if (Math.abs(speed) > 0.05 || dawns) quiet = now;
      if (context.state === 'suspended') return;
      if (now - quiet > 4) {
        void context.suspend();
        return;
      }
      const rush = Math.min(1, Math.abs(speed) / 25);
      master.gain.setTargetAtTime(on ? LOUDEST : 0, now, 0.05);
      air.gain.setTargetAtTime(rush * 0.22, now, 0.12);
      band.frequency.setTargetAtTime(180 + rush * 900, now, 0.12);
      if (!dawns || !on || now - rang < APART) return;
      if (now - rang > 2.5) note = 0;
      rang = now;
      const pitch = NOTES[note % NOTES.length]!;
      note++;
      for (const [ratio, share] of PARTIALS) {
        const tone = context.createOscillator();
        const level = context.createGain();
        const lasts = 1.6 / ratio ** 0.6;
        tone.frequency.value = pitch * ratio;
        level.gain.setValueAtTime(0, now);
        level.gain.linearRampToValueAtTime(share * 0.12, now + 0.012);
        level.gain.exponentialRampToValueAtTime(1e-4, now + lasts);
        tone.connect(level).connect(master);
        tone.start(now);
        tone.stop(now + lasts);
      }
    },
    destroy() {
      void made?.context.close();
      made = undefined;
    },
  };
}
