// The drawn cursor: the show moves it about, and the cat knocks it off the picture

import { clock } from '@typegpu/kit';
import type { Layout } from './layout.ts';

/** How a slap sends it off: up and away in board units a second, how it falls, and its spin. */
const SLAP = { x: -1.9, y: 4.6, fall: -12, spin: 11 };
/** Its own size, in board units. */
const SIZE = 0.4;

export function createCursor(layout: () => Layout) {
  let speed = 0;
  const cursor = {
    x: 0,
    y: 0,
    /** How far it is pressed down, and how far it has turned, in radians. */
    down: 0,
    turn: 0,
    /** Whether it has been knocked away, and is not back yet. */
    flung: false,

    /** Puts it upright under the picture's edge, on its way back in. */
    enter(x: number) {
      Object.assign(cursor, { x, y: cursor.under, down: 0, turn: 0, flung: false });
    },
    /** How far down it is out of sight. */
    get under() {
      const { board } = layout();
      return -(board.size[1]! - board.centre.y) / board.pitch - SIZE;
    },
    /** Moves it towards a point, unless it is in the air. */
    aim([x, y]: readonly [number, number], rate: number, dt: number) {
      if (cursor.flung) return;
      const near = clock.ease(dt, rate);
      cursor.x += (x - cursor.x) * near;
      cursor.y += (y - cursor.y) * near;
    },
    fling() {
      cursor.flung = true;
      speed = SLAP.y;
    },
    update(dt: number) {
      cursor.down -= cursor.down * clock.ease(dt, 7);
      if (!cursor.flung || cursor.y < cursor.under) return;
      speed += SLAP.fall * dt;
      cursor.x += SLAP.x * dt;
      cursor.y += speed * dt;
      cursor.turn += SLAP.spin * dt;
    },
  };
  return cursor;
}
export type Cursor = ReturnType<typeof createCursor>;
