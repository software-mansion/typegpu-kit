// What happens while nobody plays: a cursor of its own tries its luck, in a loop

import { clock } from '@typegpu/kit';
import { BUTTON, CENTRE, OPENING, type Game } from './game.ts';
import type { Layout } from './layout.ts';

/** Seconds of a loop. */
const LOOP = 11.4;
/** Where the cursor goes: from when, to where on the board, and how fast. */
const MOVES: readonly (readonly [at: number, x: number, y: number, rate: number])[] = [
  [0, 0.12, -0.06, 4.6],
  [2.6, 0.2, -0.34, 3],
  [3.2, -0.86, -0.02, 4.2],
  [4.5, 0.1, -0.98, 2.6],
  [5.6, 1.1, -0.72, 2.2],
  [7, 1.25, -1.1, 3],
  [10, 1.62, -0.66, 3],
];
const CLICKS = [0.95, 3.75, 5.05, 6.3];

export function createShow(game: Game, layout: () => Layout) {
  let time = 0;
  const cursor = { x: 1.62, y: -0.66, down: 0, shown: 1 };
  const { rig } = game;

  /** What the cat does, and when. */
  const acts: readonly (readonly [at: number, act: () => void])[] = [
    [0.35, () => game.send([3], { pace: 2.1, going: 'slink', rests: 'smug' })],
    [
      0.95,
      () => {
        game.tick(CENTRE, true);
        game.say('That is a', 'tail.');
      },
    ],
    [
      3.45,
      () => {
        game.send([0, 1, 2, 5], { pace: 3.4, going: 'long', rests: 'long' });
        game.say('Fine. Select all of the', 'cat.');
      },
    ],
    [
      6.3,
      () => {
        rig.hold('smug');
        game.say('Never mind. Press', 'Verify.');
      },
    ],
    [7.1, () => game.send([2, 1, 0, BUTTON], { pace: 4.6, rests: 'perch' })],
    [8.7, () => game.say('Verified. The cat is', 'human.')],
    [
      10.3,
      () => {
        game.tick(CENTRE, false);
        game.send([0, 1, CENTRE], { pace: 4.4, rests: 'sit' });
        game.say(...OPENING);
      },
    ],
  ];

  return {
    cursor,

    /** Starts the loop over, with the cat wherever it is. */
    restart() {
      time = LOOP - 1.1;
    },

    update(dt: number) {
      const before = time;
      time += dt;
      for (const [at, act] of acts) if (at >= before && at < time) act();
      if (time >= LOOP) time -= LOOP;

      const move = MOVES.findLast(([at]) => at <= time)!;
      const rate = clock.ease(dt, move[3]);
      cursor.x += (move[1] - cursor.x) * rate;
      cursor.y += (move[2] - cursor.y) * rate;
      if (CLICKS.some((at) => at >= before && at < time)) cursor.down = 1;
      cursor.down += -cursor.down * clock.ease(dt, 7);
      // Off the button in a narrow picture, where the cat comes to sit
      const { button } = layout().board;
      if (button.x > -1 && time > 7) cursor.y = Math.max(cursor.y, -0.7);
      game.leave();
      rig.target[0] = cursor.x;
      rig.target[1] = cursor.y;
    },

    /** Whether the cat looks at us instead of the cursor. */
    get aside() {
      return (time > 1.5 && time < 2.9) || time > 8.4;
    },
  };
}
