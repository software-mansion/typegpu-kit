// What happens while nobody plays: a cursor of its own tries its luck, in a loop

import { clock } from '@typegpu/kit';
import { BUTTON, CENTRE, OPENING, type Game } from './game.ts';
import type { Layout } from './layout.ts';

/** Seconds of a loop, and seconds the cat has to come home before the first. */
const LOOP = 14.9;
const HOME = 1.6;
/** Seconds the paw hangs over the button. */
const REACH = 0.4;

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
  { at: 3.7, to: [-0.86, -0.1], rate: 8, click: 4.35 },
  { at: 4.4, to: [-0.82, -1.1], rate: 11, click: 4.8 },
  { at: 4.85, to: [0.12, -1.12], rate: 11, click: 5.25 },
  { at: 5.3, to: [1.1, -1.12], rate: 11, click: 5.7 },
  { at: 5.75, to: [1.14, -0.14], rate: 11, click: 6.15 },
  { at: 7.6, to: 'button', rate: 3.6 },
  { at: 12.5, to: 'away', rate: 3 },
];

export function createShow(game: Game, layout: () => Layout) {
  let time = 0;
  /** Seconds it still holds its paw over the button, and whether the paw is on the way down. */
  let reach = 0;
  let pressing = false;
  /** Whether it got to the button before the cursor. */
  let beaten = false;
  /** Where the cursor waits: beside the grid, or under a tall picture's. */
  const away = (): Spot => (layout().board.button.x < -1.5 ? [1.57, -0.72] : [1.1, -1.8]);
  const cursor = { x: away()[0], y: away()[1], down: 0 };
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
        // Further to go when the button lies under the grid
        const pace = layout().board.button.x < -1.5 ? 5 : 7.5;
        game.send([7, 6, BUTTON], { pace, rests: 'perch', faces: -1 });
      },
    ],
    // Presses the button itself, with the same paw
    [8.45, () => (reach = REACH)],
    [
      12.5,
      () => {
        beaten = false;
        rig.poise(false);
        game.reset();
        game.send([3, CENTRE], { pace: 3.6, faces: -1 });
      },
    ],
  ];

  return {
    cursor,

    /** Calls the cat home and starts the loop over. */
    restart() {
      time = -HOME;
      rig.poise(false);
      reach = 0;
      pressing = false;
      beaten = false;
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
      if (pressing && rig.planted) {
        pressing = false;
        beaten = true;
        game.verify();
      }
      if (reach > 0 && rig.gathered) {
        reach -= dt;
        if (reach > 0) {
          rig.poise(true);
        } else {
          rig.slap();
          pressing = true;
        }
      }

      const move = MOVES.findLast(({ at }) => at <= time);
      const { button } = layout().board;
      // For the very spot the paw lands on, which knocks it away
      const [x, y] =
        move?.to === 'button'
          ? beaten
            ? [button.x - button.z * 0.8, button.y + button.w + 0.42]
            : [button.x + button.z - 1.04, button.y + 0.06]
          : move === undefined || move.to === 'away'
            ? away()
            : move.to;
      const rate = clock.ease(dt, beaten && move?.to === 'button' ? 11 : (move?.rate ?? 3));
      cursor.x += (x - cursor.x) * rate;
      cursor.y += (y - cursor.y) * rate;
      if (MOVES.some(({ click = -1 }) => due(click))) cursor.down = 1;
      cursor.down -= cursor.down * clock.ease(dt, 7);
    },

    /** What the cat looks at: the cursor, or none for a look at us. */
    get look() {
      const aside = (time > 1.5 && time < 3.2) || (time > 6.4 && time < 7.2) || time > 8.7;
      return aside ? undefined : cursor;
    },
  };
}
