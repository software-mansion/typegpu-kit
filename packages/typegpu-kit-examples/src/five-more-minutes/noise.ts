import { mix } from './easing.ts';
import type { Sleeper } from './sleeper.ts';

const SNORES = 3;
/** The three strokes of a Z, from and to: right and up, in its size. */
const ZED = [
  [-1, 1, 1, 1],
  [1, 1, -1, -1],
  [-1, -1, 1, -1],
] as const;
/** Tubes that either takes. */
export const MARKS = SNORES * ZED.length;
/** Arcs the bells give off: how many to a side, radii, their turn from upright, and world z. */
const ARCS = { each: 3, near: 0.36, apart: 0.1, turn: 0.95, z: -1.05 };

export type Dot = readonly [number, number, number];

/** A cubic curve's points and the radius of the tube along it. */
interface Tube {
  readonly dots: readonly [Dot, Dot, Dot, Dot];
  readonly radius: number;
}

/** Zs that rise beside the bed, while the sleeper snores, as `loud` as from 0 to 1. */
export const snores = (loud: number, seconds: number, room: number): Tube[] => {
  const tubes: Tube[] = [];
  for (let k = 0; k < SNORES; k++) {
    const rise = (seconds * 0.3 + k / SNORES) % 1;
    const size = (0.05 + rise * 0.085) * Math.min(1, rise * 6) * loud;
    const x = (0.84 + rise * 0.72 + Math.sin(rise * 9 + k) * 0.03) * room;
    const y = 0.26 + rise * 0.86;
    const turn = Math.sin(rise * 7 + k) * 0.25;
    const place = (wide: number, high: number): Dot => [
      x + size * (wide * Math.cos(turn) - high * Math.sin(turn)),
      y + size * (wide * Math.sin(turn) + high * Math.cos(turn)),
      -0.75 + rise * 0.1,
    ];
    const thick = size * 0.27 * Math.min(1, (1 - rise) * 5);
    for (const [x0, y0, x1, y1] of ZED) {
      tubes.push({
        dots: [0, 1 / 3, 2 / 3, 1].map((t) => place(mix(x0, x1, t), mix(y0, y1, t))) as [
          Dot,
          Dot,
          Dot,
          Dot,
        ],
        radius: thick,
      });
    }
  }
  return tubes;
};

/** Arcs that beat off the bells, on the tubes the Zs leave free. */
export const rings = ({ joints }: Sleeper, seconds: number): Tube[] => {
  const tubes: Tube[] = [];
  const { crown, up, right } = joints;
  for (let k = 0; k < MARKS; k++) {
    const side = k % 2 === 0 ? -1 : 1;
    const step = Math.floor(k / 2);
    const beat = (seconds * 7 + step / ARCS.each) % 1;
    const radius = ARCS.near + step * ARCS.apart + beat * ARCS.apart * 0.6;
    const spread = 0.34;
    // A cubic curve follows an arc when its handles are this long
    const handle = radius * (4 / 3) * Math.tan(spread / 2);
    const place = (angle: number, along: number): Dot => {
      const wide = side * (Math.sin(angle) * radius + Math.cos(angle) * along);
      const high = Math.cos(angle) * radius - Math.sin(angle) * along;
      return [
        crown[0] + right[0] * wide + up[0] * high,
        crown[1] + right[1] * wide + Math.abs(up[1]) * high,
        ARCS.z,
      ];
    };
    const thick = step < ARCS.each ? 0.02 * Math.sin(Math.PI * Math.min(1, beat + 0.15)) : 0;
    const from = ARCS.turn - spread;
    const to = ARCS.turn + spread;
    tubes.push({
      dots: [place(from, 0), place(from, handle), place(to, -handle), place(to, 0)],
      radius: thick,
    });
  }
  return tubes;
};
