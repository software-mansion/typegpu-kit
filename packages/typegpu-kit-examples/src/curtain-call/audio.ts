import type { Cue, Director, Heard } from './director.ts';

/** Placeholder until the sounds are written. */
export function createAudio(): Heard & {
  on: boolean;
  wake(): void;
  update(state: Director['state'], dt: number): void;
  close(): void;
} {
  return { on: true, cue(_: Cue) {}, wake() {}, update() {}, close() {} };
}
