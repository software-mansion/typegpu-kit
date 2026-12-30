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

/** How near the head a pointer must stay to be noticed, and the seconds the ghost bears it. */
const NOTICED = 1.5;
const BEARS = 0.8;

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
    [5.85, () => ghost.nap()],
    [6.05, () => ghost.feel({ left: 0, right: 0, smile: 0.7 })],
    [6.6, () => guests(3)],
    [7.75, () => ghost.feel({ left: 0, right: 1, gaze: [-0.6, 0], smile: 0.4 })],
    [
      8.25,
      () => {
        ghost.feel({ gaze: [-1, 0.2], gasp: 1 });
        ghost.raise(1);
        ghost.wake();
        ghost.go(0.9);
      },
    ],
    [
      8.85,
      () => {
        ghost.flee();
        ghost.blank();
      },
    ],
    [9.1, () => guests(2)],
    [
      10.15,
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
  let resuming = false;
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
  /** Where the reader's pointer rests, for how long it has been too near, and the shy spell. */
  let watching: Vec3 | undefined;
  let near = 0;
  let hiding = 0;

  /** The ghost's own manners while the reader is about. */
  const behave = (dt: number, touching: boolean) => {
    if (touching) {
      hiding = 0;
      near = 0;
      if (ghost.mode === 'out') {
        ghost.feel({ gaze: [0, 0.4], gasp: 0.55 });
        guests(3);
      } else guests(2);
      return;
    }
    if (ghost.mode === 'sheet') {
      guests(2);
      if (!ghost.settled) return;
      hiding += dt;
      const close = watching && Math.abs(watching[0]) < 3.6 && watching[1] < 3.4;
      if (hiding > 1.1 && !close) {
        ghost.feel({ left: 0, gaze: [0, 0.6] });
        ghost.peek(0.62);
      } else {
        ghost.blank();
        ghost.peek(0);
      }
      return;
    }
    hiding = 0;
    if (ghost.mode !== 'out' || !watching) {
      near = 0;
      if (ghost.mode === 'out') ghost.feel({ smile: 1, glee: 0.7 });
      return;
    }
    const [x, y] = ghost.head;
    const across = watching[0] - x;
    const up = watching[1] - y;
    const far = Math.hypot(across, up);
    near = far < NOTICED ? near + dt : 0;
    const gaze: [number, number] = [across / Math.max(far, 1.5), up / Math.max(far, 1.5)];
    if (near > BEARS + 0.45) {
      ghost.flee();
      near = 0;
    } else if (near > BEARS) ghost.feel({ gaze, gasp: 1 });
    else ghost.feel({ gaze, smile: 0.8 });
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
    /** Tells the ghost where a pointer hovers, or that it left. */
    hover(at: Vec3 | undefined) {
      watching = at;
    },
    /** Answers a tap: a hop and a turn from the ghost, or a look over the fold. */
    tap([x, y]: Vec3) {
      const [hx, hy] = ghost.head;
      if (ghost.mode === 'draped') ghost.wake();
      else if (ghost.mode === 'out' && Math.hypot(x - hx, y - hy) < 2.4) {
        ghost.jump(0.9);
        ghost.twirl(1);
        near = 0;
      }
    },
    update(dt: number, touching: boolean, telling: boolean) {
      idle = touching ? 0 : idle + dt;
      if (idle < PATIENCE || !telling) {
        behave(dt, touching);
        resuming = true;
        puck.shown = 0;
        return;
      }
      if (resuming) {
        // The finger comes back to the handle, or the ghost goes on to the house
        resuming = false;
        ghost.blank();
        ghost.peek(0);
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
      const present = SHOWN.some(([from, to]) => time > from && time < to);
      puck.shown += ((present ? 1 : 0) - puck.shown) * (1 - Math.exp(-dt * 9));
      puck.pressed += ((holding || time > 11.95 ? 1 : 0) - puck.pressed) * (1 - Math.exp(-dt * 16));
    },
  };
}
