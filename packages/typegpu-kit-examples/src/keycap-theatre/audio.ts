// Switches, synthesised: the thock of a cap that lands, and the patter of many. Each is a soft click
// over the knock of the case, so a crowd of them sounds like rain and not like noise

/** Voices a second at most, and how many strokes on the board call for one. */
const VOICES = 42;
const STROKES_PER_VOICE = 11;
const LOUD = 0.55;

export function createAudio() {
  let context: AudioContext | undefined;
  let master: GainNode | undefined;
  let noise: AudioBuffer | undefined;
  /** Strokes that have not sounded yet, and voices that may sound now. */
  let owed = 0;
  let budget = 0;
  let counted = 0;

  const ready = () => context?.state === 'running';

  const thock = (loud: number, delay = 0, pitch = 1, pan = 0) => {
    if (!ready()) return;
    const at = context!.currentTime + delay;
    const place = context!.createStereoPanner();
    place.pan.value = pan;
    place.connect(master!);

    // The knock: a low, short, falling tone
    const knock = context!.createOscillator();
    const body = context!.createGain();
    knock.type = 'triangle';
    knock.frequency.setValueAtTime(210 * pitch, at);
    knock.frequency.exponentialRampToValueAtTime(92 * pitch, at + 0.05);
    body.gain.setValueAtTime(0, at);
    body.gain.linearRampToValueAtTime(loud * 0.9, at + 0.003);
    body.gain.exponentialRampToValueAtTime(0.0001, at + 0.11);
    knock.connect(body).connect(place);
    knock.start(at);
    knock.stop(at + 0.12);

    // The click of plastic, dulled
    const click = context!.createBufferSource();
    const dull = context!.createBiquadFilter();
    const edge = context!.createGain();
    click.buffer = noise!;
    dull.type = 'bandpass';
    dull.frequency.value = 1500 * pitch;
    dull.Q.value = 1.1;
    edge.gain.setValueAtTime(0, at);
    edge.gain.linearRampToValueAtTime(loud * 0.5, at + 0.002);
    edge.gain.exponentialRampToValueAtTime(0.0001, at + 0.035);
    click.connect(dull).connect(edge).connect(place);
    click.start(at, Math.random() * 0.4, 0.05);
  };

  return {
    /** Whether anything can be heard. */
    get playing() {
      return ready();
    },

    /** Starts the sound, from a press or a drag, where there is any. */
    wake() {
      if (typeof AudioContext === 'undefined') return;
      if (!context) {
        context = new AudioContext();
        const limiter = context.createDynamicsCompressor();
        limiter.threshold.value = -16;
        limiter.ratio.value = 12;
        const warm = context.createBiquadFilter();
        warm.type = 'lowpass';
        warm.frequency.value = 4200;
        master = context.createGain();
        master.gain.value = LOUD;
        master.connect(warm).connect(limiter).connect(context.destination);
        noise = context.createBuffer(1, context.sampleRate / 2, context.sampleRate);
        const samples = noise.getChannelData(0);
        for (let i = 0; i < samples.length; i++) samples[i] = Math.random() * 2 - 1;
      }
      if (context.state === 'suspended') void context.resume();
    },

    /** One key, close by. */
    key(loud: number) {
      thock(loud, 0, 0.9 + Math.random() * 0.2);
    },

    /** `strokes` more keys moved somewhere on the board. */
    crowd(strokes: number) {
      if (!ready()) return;
      const since = context!.currentTime - counted;
      counted += since;
      owed = Math.min(owed + strokes / STROKES_PER_VOICE, 5);
      budget = Math.min(budget + since * VOICES, 3);
      while (owed >= 1 && budget >= 1) {
        owed--;
        budget--;
        thock(
          0.05 + Math.random() * 0.07,
          Math.random() * 0.03,
          0.75 + Math.random() * 0.7,
          Math.random() * 1.4 - 0.7,
        );
      }
    },

    destroy() {
      void context?.close();
      context = undefined;
    },
  };
}
