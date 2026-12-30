// What happens while nobody touches: a finger pulls the sheet too far, and the ghost gets its
// moment. A clock runs through cues, each played once

import type { Ghost } from './ghost.ts';
import { FACE, RAIL, type Vec3 } from './layout.ts';

/** The finger's way: seconds, then across and up, eased between. */
type Key = readonly [seconds: number, x: number, y: number];

const HANDLE = RAIL.rest + FACE.mouth;
const PATH: readonly Key[] = [
  [0, 0, HANDLE],
  [0.7, 0, 3.6],
  [1, 0.05, 4.1],
  [1.35, 0.05, 4.7],
  [1.6, 0.9, 4.5],
  [2.1, 2.3, 4.9],
  [3.1, 2.35, 5],
  [3.7, 3.4, 3.2],
  [7.4, 3.4, 1.6],
  [8.3, 0.2, 5],
  [9.2, 0.3, 4.7],
  [10.6, 0.5, 3.5],
  [11.1, 0.42, 3.2],
  [11.9, 0, HANDLE],
];
/** When the finger shows, as the seconds it comes and goes. */
const SHOWN = [
  [-1, 3.5],
  [7.5, 13],
] as const;
const LIFT = 1.36;
const LENGTH = 12.2;
/** Where the story picks up when the reader lets go of a ghost that is out and about. */
const ABOUT = 4.4;
/** Seconds without a touch before the story goes on. */
const PATIENCE = 3;

const smooth = (t: number) => t * t * (3 - 2 * t);

/** Hands of the scene the story moves. */
export interface Hands {
  readonly ghost: Ghost;
  /** Takes hold of the sheet at a point in the world. */
  readonly press: (at: Vec3) => void;
  readonly guests: (count: number) => void;
}

export function createDirector({ ghost, press, guests }: Hands) {
  const cues: readonly (readonly [number, () => void])[] = [
    [1.5, () => ghost.feel({ gaze: [0, -1] })],
    [2.2, () => ghost.feel({ gaze: [1, 0.35] })],
    [2.95, () => ghost.feel({ gaze: [0, 0], smile: 1, glee: 0.4 })],
    [
      3.25,
      () => {
        ghost.feel({ smile: 1, glee: 1 });
        ghost.raise(1);
        ghost.twirl(1);
      },
    ],
    [
      4.4,
      () => {
        ghost.raise(0);
        ghost.feel({ smile: 1, gaze: [1, 0.2] });
        ghost.visit();
      },
    ],
    [5.75, () => ghost.nap()],
    [5.95, () => ghost.feel({ left: 0, right: 0, smile: 0.7 })],
    [6.25, () => guests(3)],
    [7.75, () => ghost.feel({ left: 0, right: 1, gaze: [-0.6, 0], smile: 0.4 })],
    [8.25, () => ghost.feel({ left: 1, right: 1, gaze: [-1, 0.2], gasp: 1 })],
    [
      8.7,
      () => {
        ghost.flee();
        ghost.blank();
      },
    ],
    [8.95, () => guests(2)],
    [
      10,
      () => {
        ghost.feel({ left: 0, right: 1, gaze: [0, 0.6] });
        ghost.peek(0.62);
      },
    ],
    [
      11.05,
      () => {
        ghost.blank();
        ghost.peek(0);
      },
    ],
  ];

  let time = 0;
  let next = 0;
  let idle = PATIENCE;
  let holding = false;
  const puck = { at: [0, HANDLE, RAIL.z] as Vec3, shown: 1, pressed: 1 };

  const along = (t: number): Vec3 => {
    let k = 0;
    while (k + 1 < PATH.length && PATH[k + 1][0] <= t) k++;
    const [from, x, y] = PATH[k];
    const [to, nx, ny] = PATH[Math.min(k + 1, PATH.length - 1)];
    const share = to > from ? smooth(Math.min((t - from) / (to - from), 1)) : 0;
    return [x + (nx - x) * share, y + (ny - y) * share, RAIL.z + 0.3];
  };
  const seek = (t: number) => {
    time = t;
    next = cues.findIndex(([at]) => at >= t);
    if (next < 0) next = cues.length;
  };
  const letGo = () => {
    if (holding) ghost.release();
    holding = false;
  };

  return {
    puck,
    /** Whether the story runs, and not the reader. */
    get running() {
      return idle >= PATIENCE;
    },
    /** Stops the story for a touch. */
    interrupt() {
      if (idle >= PATIENCE) letGo();
      idle = 0;
      puck.shown = 0;
    },
    update(dt: number, touching: boolean) {
      if (idle < PATIENCE) {
        idle = touching ? 0 : idle + dt;
        if (idle < PATIENCE) return;
        // The finger comes back to the handle, or the ghost goes on to the house
        if (ghost.mode === 'sheet') seek(11.1);
        else seek(ABOUT);
      }
      const start = time === 0;
      time += dt;
      if (time >= LENGTH) seek(0);
      const at = along(time);
      if (start || (time < 0.1 && !holding)) {
        press(at);
        holding = true;
      }
      if (holding) ghost.drag(at);
      if (holding && time >= LIFT) letGo();
      while (next < cues.length && cues[next][0] <= time) cues[next++][1]();
      puck.at = at;
      const near = SHOWN.some(([from, to]) => time > from && time < to);
      puck.shown += ((near ? 1 : 0) - puck.shown) * (1 - Math.exp(-dt * 9));
      puck.pressed += ((holding || time > 11.95 ? 1 : 0) - puck.pressed) * (1 - Math.exp(-dt * 16));
    },
  };
}
