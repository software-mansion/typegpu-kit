import type { Cue } from './story.ts';

export function createAudio() {
  return {
    wake() {},
    cue(_cue: Cue) {},
    follow(_on: boolean, _charge: number, _since: number, _empty: number) {},
    destroy() {},
  };
}
