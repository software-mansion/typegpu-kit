// What happens while nobody plays: a cursor of its own tries its luck, in a loop

import type { Cursor } from './cursor.ts';
import { OPENING, type Game } from './game.ts';
import type { Layout } from './layout.ts';
import { BUTTON, CENTRE } from './squares.ts';

/** Seconds of a loop, and seconds the cat has to come home before the first. */
const LOOP = 14.9;
const HOME = 1.6;
/** When a new round begins, with the cat on its way home. */
const RESET = 13.2;

type Spot = readonly [x: number, y: number];
/** What the cursor goes for: when, where, how fast, and whether it clicks. */
interface Move {
  readonly at: number;
  readonly to: Spot | 'button' | 'away';
  readonly rate: number;
  /** When it clicks there. */
  readonly click?: number;
}
const MOVES: readonly Move[] = [
  { at: 0, to: [0.3, 0.26], rate: 4.5, click: 1.35 },
  { at: 2.4, to: [0.12, 0.02], rate: 2.5 },
  // Square after square, each a moment after the cat has left it
  { at: 3.7, to: [-1.22, 0.28], rate: 8, click: 4.35 },
  { at: 4.4, to: [-0.82, -1.1], rate: 11, click: 4.8 },
  { at: 4.85, to: [0.12, -1.12], rate: 11, click: 5.25 },
  { at: 5.3, to: [1.1, -1.12], rate: 11, click: 5.7 },
  { at: 5.75, to: [1.14, -0.14], rate: 11, click: 6.15 },
  { at: 7.9, to: 'button', rate: 5 },
  { at: RESET, to: 'away', rate: 3 },
];

export function createShow(game: Game, cursor: Cursor, layout: () => Layout) {
  let time = 0;
  /** Where the cursor waits: beside the grid, or under a tall picture's. */
  const away = (): Spot => (layout().wide ? [1.57, -0.72] : [1.1, -1.8]);
  [cursor.x, cursor.y] = away();
  const { rig } = game;

  /** What the cat does, and when. */
  const acts: readonly (readonly [at: number, act: () => void])[] = [
    [0.3, () => game.send([3], { pace: 2.1, going: 'slink', rests: 'smug' })],
    // A paw held over the gutter
    [0.54, () => rig.poise(true)],
    [0.95, () => rig.poise(false)],
    [
      1.35,
      () => {
        game.tick(CENTRE, true);
        game.say('That is a', 'tail.');
      },
    ],
    // Takes its time to pull it out
    [2.65, () => rig.hold('sit')],
    [
      3.35,
      () => {
        game.send([0, 1, 2, 5, 8], { pace: 3.1, going: 'long', rests: 'stand' });
        game.say('Fine. All of the', 'cat.');
      },
    ],
    [4.35, () => game.tick(3, true)],
    [4.8, () => game.tick(0, true)],
    [5.25, () => game.tick(1, true)],
    [5.7, () => game.tick(2, true)],
    [6.15, () => game.tick(5, true)],
    [
      6.5,
      () => {
        rig.hold('smug');
        game.say('Forget it. Press', 'Verify.');
      },
    ],
    [
      7.1,
      () => {
        // Along the top and down beside the grid, or straight down when the button lies under it
        const way = layout().wide ? [7, 6, BUTTON] : [BUTTON];
        game.send(way, { pace: 5, rests: 'perch', faces: -1 });
      },
    ],
    // Presses the button itself, with the same paw
    [8.45, () => game.slap()],
    [
      RESET,
      () => {
        rig.poise(false);
        game.reset();
        game.send(game.wayTo(CENTRE)!, { pace: 4.4, faces: -1 });
        cursor.enter(away()[0]);
      },
    ],
  ];

  return {
    /** Calls the cat home and starts the loop over. */
    restart() {
      time = -HOME;
      rig.poise(false);
      cursor.enter(away()[0]);
      game.reset();
      const way = game.wayTo(CENTRE);
      if (way) game.send(way, { pace: 3.6, faces: -1 });
      game.say(...OPENING);
    },

    update(dt: number) {
      const before = time;
      time += dt;
      const wraps = time >= LOOP;
      if (wraps) time -= LOOP;
      const due = (at: number) => (wraps ? at >= before || at < time : at >= before && at < time);
      for (const [at, act] of acts) if (due(at)) act();
      const move = MOVES.findLast(({ at }) => at <= time);
      const { button } = layout().board;
      // For the very spot the paw lands on
      const to =
        move?.to === 'button'
          ? ([button.x + button.z - 1.04, button.y + 0.06] as const)
          : move === undefined || move.to === 'away'
            ? away()
            : move.to;
      cursor.aim(to, move?.rate ?? 3, dt);
      if (MOVES.some(({ click = -1 }) => due(click))) cursor.down = 1;
    },

    /** What the cat looks at: the cursor, or none for a look at us. */
    get look() {
      const aside = (time > 1.5 && time < 3.2) || (time > 6.4 && time < 7.2) || time > 9.7;
      return aside ? undefined : cursor;
    },
  };
}
