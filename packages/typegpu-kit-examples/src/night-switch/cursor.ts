// The constellation of a mouse pointer, which comes down from the show's night to click the switch

import { clock } from '@typegpu/kit';
import { d } from 'typegpu';
import { KIND, MOVE, type Builder, type V2, type V3 } from './builder.ts';
import { SHOW } from './mechanism.ts';
import { CENTRE, RIDE, TRAVEL, BALL } from './switchgear.ts';

/** Its stars, from the one at its tip. */
const STARS: readonly V2[] = [
  [0, 0],
  [0, -9.4],
  [2.3, -7.3],
  [3.8, -10.8],
  [5.4, -10.1],
  [3.9, -6.7],
  [6.9, -6.7],
];
/** The arrow inside them. */
const FILLING = [0, 1, 2, 0, 2, 5, 0, 5, 6, 2, 3, 4, 2, 4, 5] as const;

/** Where its tip rests among the stars, in wide pictures and upright ones, and what it clicks. */
const REST = { wide: [26.5, 15.6], upright: [4, 23], z: -57 } as const;
export const CLICKED = d.vec3f(TRAVEL + 0.4, CENTRE + 3.1, RIDE + BALL + 1.5);

/** Seconds into the show when it leaves the stars, as the view closes in. */
const LEAVES = 4.4;

/** Adds the pointer in its own plane, with its tip at the origin. */
export function buildCursor({ use, corner }: Builder) {
  const flat = (points: readonly V2[], z: number) => {
    for (const [x, y] of points) corner([x, y, z], [0, 0, 1], [x, y]);
  };
  const strip = ([ax, ay]: V2, [bx, by]: V2, width: number, trim: number, z: number) => {
    const length = Math.hypot(bx - ax, by - ay);
    const [ux, uy] = [(bx - ax) / length, (by - ay) / length];
    const at = (along: number, aside: number): V2 => [
      ax + ux * along - uy * aside,
      ay + uy * along + ux * aside,
    ];
    const [from, to] = [trim, length - trim];
    const [a, b, c, e] = [at(from, -width), at(to, -width), at(to, width), at(from, width)];
    flat([a, b, c, a, c, e], z);
  };
  const next = (k: number) => STARS[(k + 1) % STARS.length]!;

  // Ink that nobody sees before the night, until it crosses the moon
  use({ kind: KIND.star, tone: 0, pivot: [0, 0], seed: 0.92, move: MOVE.point });
  flat(
    FILLING.map((k) => STARS[k]!),
    -0.1,
  );
  STARS.forEach((star, k) => strip(star, next(k), 0.5, -0.5, -0.1));

  use({ tone: 1 });
  STARS.forEach((star, k) => {
    strip(star, next(k), 0.15, 0.5, 0);
    for (let q = 0; q < 4; q++) {
      const turn = (q * Math.PI) / 2;
      const spot = (angle: number, r: number): V2 => [
        star[0] + Math.cos(angle) * r,
        star[1] + Math.sin(angle) * r,
      ];
      const [low, high] = [spot(turn - Math.PI / 4, 0.2), spot(turn + Math.PI / 4, 0.2)];
      flat([low, spot(turn, 0.8), high, star, low, high], 0.02);
    }
  });
}

/** Follows the show: how far the pointer has come down, and how hard it presses, each 0 to 1. */
export function createCursor() {
  let reach = 0;
  let press = 0;
  let pressed = false;
  return {
    get reach() {
      return reach;
    },
    get press() {
      return press;
    },
    /** Where its tip rests, in a picture as `upright` as this, 0 to 1. */
    rest(upright: number): V3 {
      const x = REST.wide[0] + (REST.upright[0] - REST.wide[0]) * upright;
      const y = REST.wide[1] + (REST.upright[1] - REST.wide[1]) * upright;
      return [x, y, REST.z];
    },
    /** Returns true on the frame it clicks. */
    update(dt: number, show = 0) {
      const down = show > LEAVES && show < SHOW.day + 0.45;
      reach += (Number(down) - reach) * clock.ease(dt, down ? 1.5 : 2.2);
      const before = pressed;
      pressed = show > SHOW.day - 0.1 && show < SHOW.day + 0.12;
      press += (Number(pressed) - press) * clock.ease(dt, 30);
      return pressed && !before;
    },
  };
}

export type Cursor = ReturnType<typeof createCursor>;
