import { d } from 'typegpu';

/** How far a link gives per unit of force on it: jersey, which its own weight stretches 4%. */
export const GIVE = 6e-7;
/** Particles the longest link spans. */
export const LONGEST = 16;

/** Which way a link holds the length between its ends. */
export const HOLDS = { always: 0, stretched: 1, squeezed: 2 };

/** A family of links: every particle and the one `reach` away, in two sweeps that share none. */
export const Link = d.struct({
  reach: d.vec2i,
  /** Which of the two sweeps. */
  odd: d.u32,
  /** One of `HOLDS`. */
  holds: d.u32,
  give: d.f32,
});

/** The knit's links in the order they are solved. */
export const LINKS = [
  // Long links carry the pull across the page in one sweep, short ones shape the folds
  ...[LONGEST, 4].flatMap((stride) => [
    { reach: [0, stride], holds: HOLDS.stretched, give: 3 * stride * stride },
    { reach: [stride, 0], holds: HOLDS.stretched, give: 3 * stride * stride },
  ]),
  { reach: [2, 0], holds: HOLDS.squeezed, give: 22 },
  { reach: [0, 2], holds: HOLDS.squeezed, give: 22 },
  { reach: [2, 2], holds: HOLDS.squeezed, give: 30 },
  { reach: [2, -2], holds: HOLDS.squeezed, give: 30 },
  { reach: [1, 1], holds: HOLDS.always, give: 14 },
  { reach: [1, -1], holds: HOLDS.always, give: 14 },
  { reach: [0, 1], holds: HOLDS.always, give: 3 },
  { reach: [1, 0], holds: HOLDS.always, give: 3 },
].flatMap(({ reach, holds, give }) =>
  [0, 1].map((odd) => ({
    reach: d.vec2i(reach[0]!, reach[1]!),
    odd,
    holds,
    give: give * GIVE,
  })),
);
