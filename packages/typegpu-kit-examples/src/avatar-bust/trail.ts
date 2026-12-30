// Where the pointer has been, for busts that are a moment behind it

/** Samples kept. */
const LENGTH = 64;

export function createTrail() {
  /** x, y and the time of each sample, in a ring. */
  const samples = new Float32Array(LENGTH * 3);
  let head = 0;
  return {
    /** Forgets everything but one place, as if the pointer had always been there. */
    start(x: number, y: number) {
      for (let i = 0; i < LENGTH; i++) samples.set([x, y, -99], i * 3);
    },
    add(x: number, y: number, time: number) {
      head = (head + 1) % LENGTH;
      samples.set([x, y, time], head * 3);
    },
    /** Where the pointer was at `time`. */
    at(time: number): readonly [number, number] {
      let i = head;
      for (let k = 0; k < LENGTH; k++) {
        i = (head - k + LENGTH) % LENGTH;
        if (samples[i * 3 + 2]! <= time) break;
      }
      return [samples[i * 3]!, samples[i * 3 + 1]!];
    },
  };
}
