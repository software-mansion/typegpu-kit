// The sound of the page: water that swells with what runs over the lips, a stone click for each
// puck and a rumble for the flood. Made on the first touch, and silent where there is no Web Audio

const LOUDNESS = 0.5;

export function createAudio() {
  let context: AudioContext | undefined;
  let master: GainNode | undefined;
  let stream: { gain: GainNode; tone: BiquadFilterNode } | undefined;
  let trickle: GainNode | undefined;
  let rumble: GainNode | undefined;

  /** Two seconds of noise that loops without a seam. */
  const noise = (on: AudioContext) => {
    const length = on.sampleRate * 2;
    const buffer = on.createBuffer(1, length, on.sampleRate);
    const data = buffer.getChannelData(0);
    let low = 0;
    for (let i = 0; i < length; i++) {
      low = low * 0.96 + (Math.random() * 2 - 1) * 0.04;
      data[i] = low * 5;
    }
    const fade = Math.floor(on.sampleRate * 0.1);
    for (let i = 0; i < fade; i++) {
      const t = i / fade;
      data[i] = data[i]! * t + data[length - fade + i]! * (1 - t);
    }
    return buffer;
  };

  const voice = (on: AudioContext, from: AudioBuffer, type: BiquadFilterType, hertz: number, rate: number) => {
    const source = on.createBufferSource();
    source.buffer = from;
    source.loop = true;
    source.loopEnd = 1.9;
    source.playbackRate.value = rate;
    const tone = on.createBiquadFilter();
    tone.type = type;
    tone.frequency.value = hertz;
    const gain = on.createGain();
    gain.gain.value = 0;
    source.connect(tone).connect(gain).connect(master!);
    source.start();
    return { gain, tone };
  };

  return {
    /** Starts the sound, from a touch. */
    wake() {
      if (context) {
        if (context.state === 'suspended') void context.resume();
        return;
      }
      if (typeof AudioContext === 'undefined') return;
      context = new AudioContext();
      const limiter = context.createDynamicsCompressor();
      limiter.threshold.value = -14;
      limiter.ratio.value = 12;
      master = context.createGain();
      master.gain.value = LOUDNESS;
      master.connect(limiter).connect(context.destination);
      const bed = noise(context);
      stream = voice(context, bed, 'lowpass', 700, 1);
      trickle = voice(context, bed, 'bandpass', 2600, 1.9).gain;
      rumble = voice(context, bed, 'lowpass', 160, 0.5).gain;
    },
    /** Follows the page: how much runs, from 0 to 1, whether it floods, and the setting. */
    follow(running: number, flooding: boolean, on: boolean) {
      if (!context || !stream) return;
      const now = context.currentTime;
      master!.gain.setTargetAtTime(on ? LOUDNESS : 0, now, 0.08);
      stream.gain.gain.setTargetAtTime(0.02 + 0.3 * running, now, 0.35);
      stream.tone.frequency.setTargetAtTime(350 + 900 * running, now, 0.4);
      trickle!.gain.setTargetAtTime(0.012 + 0.09 * running, now, 0.3);
      rumble!.gain.setTargetAtTime(flooding ? 1.5 : 0, now, flooding ? 0.12 : 0.7);
    },
    /** A puck set down on stone. */
    click(on: boolean) {
      if (!context || !on) return;
      const now = context.currentTime;
      for (const [hertz, loud, length] of [
        [190, 0.4, 0.09],
        [1240, 0.09, 0.045],
      ] as const) {
        const tone = context.createOscillator();
        const gain = context.createGain();
        tone.frequency.setValueAtTime(hertz * 1.25, now);
        tone.frequency.exponentialRampToValueAtTime(hertz, now + 0.03);
        gain.gain.setValueAtTime(0, now);
        gain.gain.linearRampToValueAtTime(loud, now + 0.004);
        gain.gain.exponentialRampToValueAtTime(0.001, now + length);
        tone.connect(gain).connect(master!);
        tone.start(now);
        tone.stop(now + length + 0.02);
      }
    },
    destroy() {
      void context?.close();
      context = undefined;
    },
  };
}
