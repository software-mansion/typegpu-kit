// What happens while nobody touches: a finger pulls the sheet too far, and the ghost gets its
// moment. A clock runs through cues, each played once

import { HOME, type Ghost, type Mode } from './ghost.ts';
import { FACE, RAIL, type Vec3 } from './layout.ts';

/** The finger's way: seconds, then across and up, eased between. */
type Key = readonly [seconds: number, x: number, y: number];

const GRASP = RAIL.rest + FACE.mouth;
const PATH: readonly Key[] = [
  [0, 1.5, 1.1],
  [0.4, 0, GRASP],
  [0.55, 0, GRASP],
  // Up to where a sheet should stop, and a moment there
  [1.05, 0, 3.12],
  [1.4, 0, 3.05],
  [1.68, 0, 3.68],
  // Startled off its face, to one side
  [1.84, 2.1, 4.3],
  [3.1, 2.25, 4.5],
  [3.6, 3.2, 3.6],
  [8.5, 3.4, 1.6],
  [9.4, 0.5, 5],
  [10.3, 0.5, 4.6],
  [11.8, 0.8, 3.95],
  [12.4, 0.7, 3.7],
  [13.2, 1.5, 1.1],
];
/** When the finger shows, as the seconds it comes and goes. */
const SHOWN = [
  [0, 3.1],
  [8.6, 14],
] as const;
/** When it takes the handle, and about when the ghost throws it off. */
const TAKES = 0.45;
const LIFTS = 1.68;
/** When it lets go over the house, and opens an eye again. */
const NAPS = 7.1;
const STIRS = 8.9;
/** When it looks over the fold, and the material row at the fold as it does. */
const PEEKS = 11.55;
const BROW = 0.62;
const LENGTH = 13.2;
/** Where the story picks up after the reader: the finger comes back to the handle of a sheet, a
 * ghost that is about goes on to the house, and one that naps there stirs. */
const RESUMES: Record<Mode, number> = { sheet: 12.45, out: 5.4, draped: STIRS - 0.05, off: 12.45 };
/** Seconds without a touch before the story goes on. */
const PATIENCE = 3;

/** How near the head a pointer must stay to be noticed, and the seconds the ghost bears it. */
const NOTICED = 1.5;
const BEARS = 0.8;
/** Seconds it cheers when tapped. */
const CHEERS = 1.2;

const clamp = (t: number) => Math.min(Math.max(t, 0), 1);
const smooth = (t: number) => t * t * (3 - 2 * t);

const along = (t: number): Vec3 => {
  let k = 0;
  while (k + 1 < PATH.length && PATH[k + 1][0] <= t) k++;
  const [from, x, y] = PATH[k];
  const [to, nx, ny] = PATH[Math.min(k + 1, PATH.length - 1)];
  const share = to > from ? smooth(Math.min((t - from) / (to - from), 1)) : 0;
  return [x + (nx - x) * share, y + (ny - y) * share, RAIL.z + 0.3];
};

/** Hands of the scene the story moves. */
export interface Hands {
  readonly ghost: Ghost;
  /** Takes hold of the sheet at a point in the world. */
  readonly press: (at: Vec3) => void;
  readonly guests: (count: number) => void;
}

export function createDirector({ ghost, press, guests }: Hands) {
  const letGo = () => {
    if (holding) ghost.release();
    holding = false;
  };
  /** Ends whatever the story has the finger and the ghost in the middle of. */
  const breakOff = () => {
    letGo();
    ghost.raise(0);
    ghost.shrink(0, 0);
  };
  const cues: readonly (readonly [number, () => void])[] = [
    [
      TAKES,
      () => {
        press([0, GRASP, RAIL.z + 0.3]);
        holding = true;
      },
    ],
    [2.45, () => ghost.feel({ gaze: [0, -1] })],
    [2.9, () => ghost.feel({ gaze: [1, 0.1] })],
    [3.4, () => ghost.feel({ gaze: [0, 0], smile: 1, glee: 0.4 })],
    // Too shy to be looked at: it turns its side, one arm up, and squints back
    [
      3.9,
      () => {
        ghost.feel({ left: 0.45, right: 0.7, smile: 1, glee: 0.5 });
        ghost.shrink(-0.55, 0.2);
        ghost.raise(0, 0.95);
      },
    ],
    // Then it cannot help itself
    [4.6, () => ghost.cheer(0.55)],
    [
      5.6,
      () => {
        ghost.raise(0);
        ghost.feel({ smile: 1, gaze: [0.7, 0.2] });
        ghost.visit();
      },
    ],
    [6.3, () => ghost.feel({ smile: 1, glee: 0.6 })],
    [NAPS, () => ghost.nap()],
    [7.3, () => ghost.feel({ left: 0, right: 0, smile: 0.7 })],
    [7.8, () => guests(3)],
    [STIRS, () => ghost.feel({ left: 0, right: 1, gaze: [-0.6, 0], smile: 0.4 })],
    [
      9.4,
      () => {
        ghost.feel({ gaze: [-1, 0.2], gasp: 1 });
        ghost.wake();
      },
    ],
    [
      10.35,
      () => {
        ghost.flee();
      },
    ],
    [10.6, () => guests(2)],
    [
      PEEKS,
      () => {
        ghost.feel({ left: 0, right: 1, gaze: [0, 0.6] });
        ghost.peek(BROW);
      },
    ],
    [
      12.4,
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
  /** Whether the story may play. */
  let told = true;
  const puck = { at: [0, GRASP, RAIL.z] as Vec3, shown: 0, pressed: 0 };

  const seek = (t: number) => {
    time = t;
    next = cues.findIndex(([at]) => at >= t);
    if (next < 0) next = cues.length;
  };
  /** Where the reader's pointer rests, for how long it has been too near, and the shy spell. */
  let watching: Vec3 | undefined;
  let near = 0;
  let hiding = 0;
  /** Seconds left of a cheer that answers a tap. */
  let cheering = 0;

  /** The ghost's own manners while the reader is about. */
  const behave = (dt: number, touching: boolean) => {
    if (ghost.mode !== 'draped') guests(2);
    if (cheering > 0) {
      cheering -= dt;
      if (cheering <= 0) ghost.raise(0);
      else if (ghost.mode === 'out') return;
    }
    if (touching) {
      hiding = 0;
      near = 0;
      if (ghost.mode === 'out') ghost.feel({ gaze: [0, 0.4], gasp: 0.55 });
      return;
    }
    if (ghost.mode === 'sheet') {
      if (!ghost.settled) return;
      hiding += dt;
      const close = watching && Math.abs(watching[0]) < 3.6 && watching[1] < 3.9;
      if (hiding > 1.1 && !close) {
        ghost.feel({ left: 0, gaze: [0, 0.6] });
        ghost.peek(BROW);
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

  const interrupt = () => {
    if (idle >= PATIENCE && told) breakOff();
    idle = 0;
    puck.shown = 0;
  };

  return {
    puck,
    /** Seconds since the reader last touched anything. */
    get alone() {
      return idle;
    },
    /** Stops the story for a touch. */
    interrupt,
    /** Tells the ghost where a pointer hovers, or that it left. Near enough, it ends the story. */
    hover(at: Vec3 | undefined) {
      watching = at;
      if (at && ghost.mode !== 'off' && ghost.covers(at)) interrupt();
    },
    /** Answers a tap: a ghost cheers, and one that naps wakes. */
    tap([x, y]: Vec3) {
      const [hx, hy] = ghost.head;
      if (ghost.mode === 'draped') ghost.wake();
      else if (ghost.mode === 'out' && Math.hypot(x - hx, y - hy) < 2.4) {
        ghost.cheer(0.9);
        cheering = CHEERS;
        near = 0;
      }
    },
    update(dt: number, touching: boolean, telling: boolean) {
      idle = touching ? 0 : idle + dt;
      if (told && !telling) breakOff();
      told = telling;
      if (idle < PATIENCE || !telling) {
        behave(dt, touching);
        resuming = true;
        puck.shown = 0;
        return;
      }
      if (resuming) {
        resuming = false;
        if (ghost.mode === 'sheet') ghost.blank();
        ghost.peek(0);
        seek(RESUMES[ghost.mode]);
      }
      time += dt;
      // It naps only once it is there, and peeks only over a sheet at rest, however long the way
      const cue = next < cues.length ? cues[next][0] : LENGTH;
      const early =
        (cue === NAPS && ghost.mode === 'out' && !ghost.arrived) ||
        (cue === PEEKS && ghost.mode === 'sheet' && !ghost.settled);
      if (early) time = Math.min(time, cue - 1e-3);
      if (time >= LENGTH) seek(0);
      const at = along(time);
      // Out of the sheet's reach it follows the ghost, which floats higher in a tall picture
      const aloft = smooth(clamp((time - LIFTS) * 2)) * (1 - smooth(clamp((time - 10.3) / 1.4)));
      at[1] += (ghost.home - HOME) * aloft;
      if (holding && ghost.mode !== 'sheet') letGo();
      if (holding) ghost.drag(at);
      while (next < cues.length && cues[next][0] <= time) cues[next++][1]();
      puck.at = at;
      const present = SHOWN.some(([from, to]) => time > from && time < to);
      puck.shown += ((present ? 1 : 0) - puck.shown) * (1 - Math.exp(-dt * 9));
      puck.pressed +=
        ((holding || (time > TAKES - 0.1 && time < TAKES) ? 1 : 0) - puck.pressed) *
        (1 - Math.exp(-dt * 16));
    },
  };
}
