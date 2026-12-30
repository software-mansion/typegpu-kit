// The washing lines: strings under tension that sag below what hangs on them, and ring when it goes

import { d } from 'typegpu';

/** Points along a line, and lines at most. */
export const NODES = 64;
export const ROPES = 4;
/** How fast a wave runs along a line, in metres a second. */
const RING = 9.5;
/** Speed a line loses, per second. */
const LOSS = 1.5;
/** What the line itself weighs, as a load at each point. */
const OWN = 0.35;

export interface Rope {
  /** Height and depth where it leaves the pulleys, and half its length. */
  readonly y: number;
  readonly z: number;
  readonly half: number;
}

/** Sags and swings of each line around the straight one between its pulleys. */
export function createRopes(ropes: readonly Rope[]) {
  const lines = ropes.map((rope) => ({
    ...rope,
    gap: (rope.half * 2) / (NODES - 1),
    drop: new Float32Array(NODES),
    dropSpeed: new Float32Array(NODES),
    sway: new Float32Array(NODES),
    swaySpeed: new Float32Array(NODES),
    load: new Float32Array(NODES),
  }));

  const spread = (line: (typeof lines)[number], x: number) => {
    const at = Math.min(Math.max((x + line.half) / line.gap, 0), NODES - 1.001);
    return [Math.floor(at), at % 1] as const;
  };

  return {
    lines,
    /** Hangs `weight` on a line at `x` until the next step. */
    hang(index: number, x: number, weight: number) {
      const line = lines[index]!;
      const [node, share] = spread(line, x);
      line.load[node]! += (weight * (1 - share)) / line.gap;
      line.load[node + 1]! += (weight * share) / line.gap;
    },
    /** Knocks a line at `x`, down and towards the camera, in metres a second. */
    knock(index: number, x: number, down: number, out: number) {
      const line = lines[index]!;
      const [node] = spread(line, x);
      for (let i = -3; i <= 3; i++) {
        const at = node + i;
        if (at < 1 || at > NODES - 2) continue;
        line.dropSpeed[at]! -= down * (1 - Math.abs(i) / 4);
        line.swaySpeed[at]! += out * (1 - Math.abs(i) / 4);
      }
    },
    step(dt: number, wind: number) {
      for (const line of lines) {
        const pull = (RING / line.gap) ** 2;
        const { drop, dropSpeed, sway, swaySpeed, load } = line;
        for (let i = 1; i < NODES - 1; i++) {
          const bend = drop[i - 1]! - 2 * drop[i]! + drop[i + 1]!;
          const lean = sway[i - 1]! - 2 * sway[i]! + sway[i + 1]!;
          dropSpeed[i]! += (bend * pull - load[i]! - OWN - dropSpeed[i]! * LOSS) * dt;
          swaySpeed[i]! +=
            (lean * pull + wind * (0.25 + load[i]! * 0.1) - swaySpeed[i]! * LOSS) * dt;
        }
        for (let i = 1; i < NODES - 1; i++) {
          drop[i]! += dropSpeed[i]! * dt;
          sway[i]! += swaySpeed[i]! * dt;
        }
        load.fill(0);
      }
    },
    /** Where a line is at `x`. */
    at(index: number, x: number, out = d.vec3f()) {
      const line = lines[index]!;
      const [node, share] = spread(line, x);
      out.x = x;
      out.y = line.y + line.drop[node]! * (1 - share) + line.drop[node + 1]! * share;
      out.z = line.z + line.sway[node]! * (1 - share) + line.sway[node + 1]! * share;
      return out;
    },
  };
}

export type Ropes = ReturnType<typeof createRopes>;
