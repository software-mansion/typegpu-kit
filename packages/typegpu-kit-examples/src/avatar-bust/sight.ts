// Which way the busts look: from their eyes, wherever a lean has taken them, to the pointer or to
// each other, in head units

import { RING } from './bust.ts';
import { leaned, type Layout } from './layout.ts';
import { clamp } from './poise.ts';

export type Way = readonly [number, number, number];

/** Head units to the plane the pointer moves in, from the wall and from a bust that is out. */
const NEAR = 2.8;
const CLOSE = 1.7;
/** The farthest aside anyone looks, as a slope: past it, pupils would leave the reader's sight. */
const ASIDE = 1.7;

/** The way from member `index`, `lean` out of its ring, to a point in pixels. */
export function wayTo(layout: Layout, index: number, lean: number, x: number, y: number): Way {
  const { middle, swell } = leaned(layout, index, lean);
  const near = NEAR + (CLOSE - NEAR) * clamp(lean, 0, 1);
  const unit = layout.unit * swell;
  const across = clamp((x - middle.x) / unit, -ASIDE * near, ASIDE * near);
  return [across, -(y - middle.y) / unit - 0.06, near];
}

/** The way from one member to another. */
export function wayBetween({ spots, unit }: Layout, from: number, to: number): Way {
  const [a, b] = [spots[from]!, spots[to]!];
  return [clamp((b.x - a.x) / unit, -1.5, 1.5), -(b.y - a.y) / unit, 0.9];
}

/** The member under a point, whoever leans over the others first, or -1. */
export function under(
  layout: Layout,
  members: readonly { readonly lean: number }[],
  x: number,
  y: number,
) {
  let found = -1;
  let most = -1;
  members.forEach(({ lean }, i) => {
    const { middle, swell } = leaned(layout, i, lean);
    const spot = layout.spots[i]!;
    const out = Math.hypot(middle.x - x, middle.y - y) < layout.unit * swell;
    const home = Math.hypot(spot.x - x, spot.y - y) < layout.unit * RING;
    const rank = out ? 1 + Math.max(lean, 0) : home ? 0.5 : -1;
    if (rank > most) [found, most] = [i, rank];
  });
  return found;
}
