// The camera's moves: what each phase adds to the reader's own orbit, and how it stands back in a
// narrow picture

import { clock, type cameras } from '@typegpu/kit';
import { COIN, THINGS, type V3 } from './stage.ts';

/** The camera at rest, in a wide picture and in a tall one. */
export const REST = {
  yaw: 0.38,
  pitch: 0.76,
  distance: 3.65,
  target: [-0.03, -0.08, 0.13],
} as const;
const TALL = { yaw: 0.2, pitch: 0.92 } as const;

/** The pitches the reader can tilt the camera to. */
export const PITCHES = [0.12, 1.45] as const;

export type Move = 'still' | 'yank' | 'coin' | 'laying' | 'tumble' | 'spill';
interface Offset {
  readonly yaw: number;
  readonly pitch: number;
  readonly distance: number;
  /** Metres the target moves up, and towards the viewer. */
  readonly height: number;
  readonly ahead: number;
  /** Metres it moves to the right. */
  readonly aside: number;
}
const MOVES: Readonly<Record<Move, Offset & { readonly rate: number }>> = {
  still: { yaw: 0, pitch: 0, distance: 0, height: 0, ahead: 0, aside: 0, rate: 1.7 },
  yank: { yaw: 0.16, pitch: -0.32, distance: -0.6, height: 0.02, ahead: 0.16, aside: 0, rate: 1.7 },
  coin: {
    yaw: 0.2,
    pitch: -0.12,
    distance: -1.45,
    height: 0.09,
    ahead: -0.05,
    aside: -0.1,
    rate: 1,
  },
  laying: { yaw: 0.04, pitch: -0.06, distance: 0.5, height: 0.1, ahead: 0, aside: 0, rate: 2.2 },
  tumble: { yaw: 0.14, pitch: -0.1, distance: 1, height: -0.3, ahead: 0.5, aside: 0, rate: 2 },
  spill: {
    yaw: 0.12,
    pitch: 0.04,
    distance: 1.5,
    height: -0.44,
    ahead: 0.85,
    aside: 0.1,
    rate: 2.2,
  },
};
/** The moves that come nearer, and metres to the right a tall picture looks in them. */
const nears: ReadonlySet<Move> = new Set(['yank', 'coin']);
const ASIDE = 0.07;
/** How near the viewer the coin stands at first. */
const HOME = THINGS[COIN]!.at[1];
const PARTS = ['yaw', 'pitch', 'distance', 'height', 'ahead', 'aside'] as const;

export function createShot(view: ReturnType<typeof cameras.orbit>) {
  const now = { yaw: 0, pitch: 0, distance: 0, height: 0, ahead: 0, aside: 0 };
  /** How much farther the eye stands in a narrow picture, and how tall that is, from 0 to 1. */
  let fit = 1;
  let tall = 0;

  /** Moves the goal within its limits and says by how much. */
  const nudge = (
    part: 'distance' | 'pitch',
    by: number,
    [low, high]: readonly [number, number],
  ) => {
    const from = view.goal[part];
    view.goal[part] = Math.min(Math.max(from + by, low), high);
    return view.goal[part] - from;
  };

  return {
    get tall() {
      return tall;
    },
    /** Stands the camera so the phone fits a picture `aspect` times as wide as it is high. */
    frameUp(aspect: number) {
      const wanted = Math.max(1, 0.9 / aspect);
      const taller = Math.min(Math.max((1.1 - aspect) / 0.55, 0), 1);
      if (wanted === fit && taller === tall) return;
      view.goal.distance *= wanted / fit;
      view.goal.yaw += (TALL.yaw - REST.yaw) * (taller - tall);
      view.goal.pitch += (TALL.pitch - REST.pitch) * (taller - tall);
      fit = wanted;
      tall = taller;
      view.jump();
    },
    /** Eases towards `move` by `dt` seconds, on top of the reader's own orbit, with the coin at `coin`. */
    film(move: Move, dt: number, coin: V3) {
      const to = MOVES[move];
      const share = clock.ease(dt, to.rate);
      // A tall picture has less room to come nearer in
      const near = 1 - tall * 0.75;
      const { goal } = view;
      for (const part of PARTS) {
        const nearer = part === 'distance' && to[part] < 0;
        let wanted = to[part];
        if (nearer) wanted *= near;
        // It follows the coin, which stands a little right of the letters
        if (part === 'aside') {
          const wide = move === 'coin' ? wanted + coin[0] : wanted;
          // A tall one keeps the phone, which turns to the right, between its edges
          wanted = wide + ((nears.has(move) ? ASIDE : 0) - wide) * tall;
        }
        if (part === 'ahead' && move === 'coin') wanted += (coin[2] - HOME) * 0.5 * (1 - tall);
        let step = (wanted - now[part]) * share;
        // Only what the orbit's limits let through counts, so that the way back leads home
        if (part === 'height') goal.target[1] += step;
        else if (part === 'ahead') goal.target[2] += step;
        else if (part === 'aside') goal.target[0] += step;
        else if (part === 'distance') step = nudge(part, step * fit, view.distanceRange) / fit;
        else if (part === 'pitch') step = nudge(part, step, PITCHES);
        else goal.yaw += step;
        now[part] += step;
      }
    },
  };
}
