// The ways words take through the air: out of a mouth and round into the body, or over the page

import type { Call } from './call.ts';
import { CAST } from './cast.ts';
import type { Layout, Rect } from './layout.ts';

type Point = readonly [number, number];

/** A shout's way over the whole page, under the face of whoever shouts. `long` is how wide the
 * word is, in letter heights. */
export function overPage(
  start: Point,
  rect: Rect,
  long: number,
  layout: Layout,
  [width, height]: Point,
) {
  // Over the page, but on the one who shouts where the page is tall
  const goal: Point = [width / 2, layout.wide ? height * 0.66 : rect.y + rect.h * 0.7];
  const by: Point = [(start[0] + goal[0]) / 2, (start[1] + goal[1]) / 2];
  return { loud: true, start, by, goal, size: Math.min(height * 0.56, (width * 0.76) / long) };
}

/** A spoken word's way out of the mouth, round and into the chest. */
export function intoBody(start: Point, { w, h }: Rect, long: number, call: Call, who: number) {
  const { yaw, said } = call.people[who]!;
  // A profile speaks ahead of it, a face to either side in turn
  const profile = CAST[who]!.rest > 0.5;
  const side = profile ? Math.sign(yaw) : said % 2 ? 1 : -1;
  const [out, down] = profile ? [0.62, 0.34] : [0.75, 0.05];
  const by: Point = [start[0] + side * out * h, start[1] + down * h];
  const goal: Point = [start[0] - (profile ? side * 0.42 * h : 0), start[1] + 0.5 * h];
  return { loud: false, start, by, goal, size: Math.min(h * 0.17, (w * 0.6) / long) };
}
