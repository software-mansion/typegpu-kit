import { d } from 'typegpu';
import { expect, it } from 'vitest';
import * as tone from '../../src/post/tone.ts';

it.each(['aces', 'neutral', 'reinhard'] as const)('inverts %s below its white', (name) => {
  for (const color of [
    d.vec3f(0.01, 0.02, 0.005),
    d.vec3f(0.2, 0.5, 0.4),
    d.vec3f(1.5, 0.9, 1.1),
  ]) {
    const back = tone[`${name}Inverse`](tone[name](color));
    for (const c of ['x', 'y', 'z'] as const) expect(back[c]).toBeCloseTo(color[c], 2);
  }
});
