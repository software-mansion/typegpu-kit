// What happens on the wall while nobody touches it: a cursor of its own whips across it, wakes one
// member, pokes another once too often, and lies where it was blown while they pretend not to look
// and put on sunglasses, one after the other

import { leaned, type Layout } from './layout.ts';

/** Seconds a round takes. */
export const ROUND = 13.1;

/** Whom the cursor wakes and whom it pokes, round by round. */
const PAIRS = [
  { star: 5, victim: 0 },
  { star: 4, victim: 2 },
  { star: 6, victim: 1 },
  { star: 7, victim: 3 },
] as const;
export const pairOf = (round: number) => PAIRS[round % PAIRS.length]!;

/** While all of them watch the cursor, after a look at you; while it is on the star; and while the star is out. */
export const WATCHED: Span = [0.2, 7.9];
export const HOVER: Span = [1.35, 5.15];
export const LOOM: Span = [2.15, 5.05];
/** Until when the star only has eyes for you. */
export const GREETING = 3.15;
/** While they keep their eyes wide open, so that all of them are seen to jump. */
export const OPENING: Span = [0, 1.2];
/** When it clicks on the star, when it pokes the victim, and when the glasses come out: the
 * victim's first, then everyone's, the farthest one's last by `SPREAD` seconds. */
export const CLICK = 1.6;
export const POKE = 5.75;
export const SHADES = 9.2;
export const SPREAD = 0.55;
/** While the sleeper looks over his at the cursor on the floor, with one eye. */
export const PEEK: Span = [11.35, 12.2];
/** From when they stare at you again. */
export const STARE = 9.2;

type Span = readonly [number, number];
export const within = (t: number, [from, to]: Span) => t >= from && t < to;

/** Where the cursor is headed: a point of the wall from 0 to 1, or a place by the star or victim. */
type Stop = readonly [x: number, y: number] | 'chin' | 'left brow' | 'right brow' | 'nose';

/** The cursor's stops until it is blown away, with when it sets off for each and gets there. */
const PATH: readonly { readonly from: number; readonly by: number; readonly to: Stop }[] = [
  { from: 0.2, by: 0.45, to: [0.14, 0.49] },
  { from: 0.72, by: 1.02, to: [0.8, 0.45] },
  { from: 1.1, by: 1.5, to: 'chin' },
  { from: 3.15, by: 3.6, to: 'left brow' },
  { from: 3.85, by: 4.6, to: 'right brow' },
  { from: 5.05, by: 5.55, to: 'nose' },
];
/** Where it lands, from which it also starts, and how it flies there. */
const FLOOR = [0.485, 0.91] as const;
const FLOWN = 1.15;
/** How it lies, in radians, and when it gets up again. */
const LYING = 1.95;
const UP = 12.7;

/** Puts the cursor where it is at `t` in `out`, in pixels and radians, blown away at `blast`. */
export function cursorAt(
  t: number,
  blast: number,
  round: number,
  layout: Layout,
  out: { x: number; y: number; turn: number },
) {
  const { spots, unit, width, height } = layout;
  const { star, victim } = pairOf(round);
  const placeOf = (stop: Stop): readonly [number, number] => {
    if (stop === 'chin') return [spots[star]!.x + unit * 0.85, spots[star]!.y + unit * 0.75];
    if (stop === 'nose') return [spots[victim]!.x + unit * 0.1, spots[victim]!.y + unit * 0.2];
    if (typeof stop !== 'string') return [stop[0] * width, stop[1] * height];
    const { middle, swell } = leaned(layout, star, 1);
    const side = stop === 'left brow' ? -0.6 : 0.3;
    return [middle.x + side * unit * swell, middle.y - 0.86 * unit * swell];
  };
  const [toX, toY] = [FLOOR[0] * width, FLOOR[1] * height];
  let [x, y] = [toX, toY];
  out.turn = 0;
  for (const { from, by, to } of PATH) {
    if (t <= from) break;
    const [nextX, nextY] = placeOf(to);
    // Off fast, then settling, as a hand moves, and along an arc
    const eased = 1 - (1 - Math.min((t - from) / (by - from), 1)) ** 3;
    const bow = Math.sin(eased * Math.PI) * 0.05 * height;
    x += (nextX - x) * eased;
    y += (nextY - y) * eased + bow * (nextX > x ? -1 : 1);
  }
  const poked = t - POKE;
  // A nudge at every poke
  if (poked > -0.1 && poked < 0.1) y -= unit * 0.12 * (1 - Math.abs(poked) / 0.1);
  if (t > blast) {
    const s = Math.min((t - blast) / FLOWN, 1);
    // Off with the dust, then down as it falls, with one bounce
    const down = Math.min(s / 0.72, 1);
    const bounce = s < 0.72 ? 0 : 0.06 * height * Math.sin(((s - 0.72) / 0.28) * Math.PI);
    x += (toX - x) * (1 - (1 - s) ** 1.8);
    y += (toY - y) * (0.6 * down + 0.4 * down ** 3) - bounce;
    // Tumbling, from upright to how it lies
    const way = toX > spots[victim]!.x ? 1 : -1;
    out.turn = way * (LYING + 2 * Math.PI) * (1 - (1 - s) ** 1.7);
    if (t > UP) out.turn *= Math.max(1 - (t - UP) / 0.35, 0);
  }
  out.x = x;
  out.y = y;
}
