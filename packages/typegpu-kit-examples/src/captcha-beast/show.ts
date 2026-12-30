// What happens while nobody plays: a cursor of its own tries its luck, in a loop

import { clock } from '@typegpu/kit';
import { BUTTON, CENTRE, OPENING, type Game } from './game.ts';
import type { Layout } from './layout.ts';

/** Seconds of a loop, and seconds the cat has to come home before the first. */
const LOOP = 13.4;
const HOME = 1.3;

type Spot = readonly [x: number, y: number];
/** Where the cursor waits, and what it goes for: when, where, how fast, and whether it clicks. */
const AWAY: Spot = [1.64, -0.72];
interface Move {
  readonly at: number;
  readonly to: Spot | 'button';
  readonly rate: number;
  /** When it clicks there. */
  readonly click?: number;
}
const MOVES: readonly Move[] = [
  { at: 0, to: [0.3, 0.1], rate: 4.5, click: 1.2 },
  { at: 2.4, to: [0.12, 0.02], rate: 2.5 },
  // Square after square, each a moment after the cat has left it
  { at: 3.7, to: [-0.86, -0.1], rate: 8, click: 4.35 },
  { at: 4.4, to: [-0.82, -1.1], rate: 11, click: 4.8 },
  { at: 4.85, to: [0.12, -1.12], rate: 11, click: 5.25 },
  { at: 5.3, to: [1.1, -1.12], rate: 11, click: 5.7 },
  { at: 5.75, to: [1.14, -0.14], rate: 11, click: 6.15 },
  { at: 6.9, to: 'button', rate: 3.4 },
  { at: 11, to: AWAY, rate: 3 },
];

export function createShow(game: Game, layout: () => Layout) {
  let time = 0;
  const cursor = { x: AWAY[0], y: AWAY[1], down: 0 };
  const { rig } = game;

  /** What the cat does, and when. */
  const acts: readonly (readonly [at: number, act: () => void])[] = [
    [0.35, () => game.send([3], { pace: 2.1, going: 'slink', rests: 'smug' })],
    // A paw held over the gutter
    [0.5, () => rig.poise(true)],
    [0.82, () => rig.poise(false)],
    [
      1.2,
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
        game.send([7, 6, BUTTON], { pace, rests: 'perch' });
      },
    ],
    // Presses the button itself, with the same paw
    [8.55, () => rig.poise(true)],
    [8.85, () => rig.poise(false)],
    [8.96, game.verify],
    [
      11.3,
      () => {
        game.reset();
        game.send([3, CENTRE], { pace: 3.6, rests: 'sit' });
      },
    ],
  ];

  return {
    cursor,

    /** Calls the cat home and starts the loop over. */
    restart() {
      time = -HOME;
      rig.poise(false);
      game.reset();
      const way = game.wayTo(CENTRE);
      if (way && way.length > 0) game.send(way, { pace: 3.6 });
      game.say(...OPENING);
    },

    update(dt: number) {
      const before = time;
      time += dt;
      const due = (at: number) => at >= before && at < time;
      for (const [at, act] of acts) if (due(at)) act();

      const move = MOVES.findLast(({ at }) => at <= time);
      const { button } = layout().board;
      // Beside the button's word, where the cat leaves it room
      const [x, y] =
        move?.to === 'button' ? [button.x - button.z * 0.85, button.y - 0.02] : (move?.to ?? AWAY);
      const rate = clock.ease(dt, move?.rate ?? 3);
      cursor.x += (x - cursor.x) * rate;
      cursor.y += (y - cursor.y) * rate;
      if (MOVES.some(({ click = -1 }) => due(click))) cursor.down = 1;
      cursor.down -= cursor.down * clock.ease(dt, 7);
      if (time >= LOOP) time -= LOOP;
    },

    /** What the cat looks at: the cursor, or none for a look at us. */
    get look() {
      const aside = (time > 1.5 && time < 3.2) || (time > 6.4 && time < 7.2) || time > 8.7;
      return aside ? undefined : cursor;
    },
  };
}
