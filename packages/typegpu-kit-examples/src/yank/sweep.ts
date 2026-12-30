// How the front hem of the next cloth is carried over the phone

import { PHONE, type V3 } from './stage.ts';

/** The hem's way over the phone as the next cloth is laid: share of the time, then the place. */
const SWEEP: readonly (readonly [number, V3])[] = [
  // Out from under the phone, where the folded cloth waits, then up, over and down in front
  [0, [0, -0.13, -PHONE.half[1] + 0.06]],
  [0.1, [0, -0.1, -PHONE.half[1] - 0.13]],
  [0.2, [0, 0.17, -PHONE.half[1] - 0.05]],
  [0.74, [0, 0.21, PHONE.half[1] - 0.05]],
  [0.87, [0, 0.05, PHONE.half[1] + 0.13]],
  [1, [0, -0.2, PHONE.half[1] + 0.04]],
];

/** Writes to `out` where the hem is after `share` of its way, from 0 to 1. */
export const sweepAt = (share: number, out: V3) => {
  let k = 0;
  while (k + 2 < SWEEP.length && share > SWEEP[k + 1]![0]) k++;
  const [from, a] = SWEEP[k]!;
  const [to, b] = SWEEP[k + 1]!;
  const t = Math.min(Math.max((share - from) / (to - from), 0), 1);
  for (let i = 0; i < 3; i++) out[i] = a[i]! + (b[i]! - a[i]!) * t;
};
