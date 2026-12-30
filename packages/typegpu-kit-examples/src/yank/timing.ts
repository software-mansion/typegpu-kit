// How long each part of a round lasts, and how the hands pull

import type { V3 } from './stage.ts';

/** Seconds of the viewer's time each phase lasts. */
export const LASTS = {
  rest: 0.3,
  tug: 0.62,
  slack: 5,
  after: 5.8,
  spill: 2.1,
  lift: 0.45,
  lay: 1.05,
  drop: 0.75,
};
/** Seconds after the last touch before the idle hand pulls again. */
export const PATIENCE = 6;
/** Where the idle hand tugs and yanks, towards the viewer and to the right. */
export const AWAY: V3 = [0.5, -0.02, 0.866];
/** The idle hand's slow pull, which takes everything with it, in metres per second. */
export const SLOW = 1.35;
/** Of every so many idle rounds, the second is too slow. */
export const FAILS_EVERY = 3;
/** Seconds of its own time the slow pull lasts, and how fast time runs once things fall. */
export const DRAWN = 2.35;
export const FALLING = 0.3;
/** Seconds in which it gathers speed, slowly enough for the cloth to take everything along. */
export const GATHERS = 1.5;
/** So many things still standing are as good as none. */
export const FEW = 2;
/** Seconds after a slow pull that dropped only some of them until its verdict. */
export const PARTLY = 1.6;
/** Seconds a verdict is safe from the next press. */
export const READ = 1.4;
/**
 * How fast a yank reaches its speed, in metres per second squared, how far it goes on, and how high
 * and often, in turns a metre, the hand flicks on the way, which runs up the cloth as a ripple.
 */
export const SNATCH = { rate: 160, reach: 5.5, flick: 0.035, often: 1 };
/** Seconds after a flick begins in which its top speed still counts. */
export const MEASURE = 0.055;
/** How far a hand rises as it pushes the cloth back over the phone, by the metre, and at most. */
export const RISE = { by: 1.6, most: 0.2 };
/** The fastest a pointer pulls, in metres per second. */
export const FASTEST = 14;
/** Metres the things hover over the glass while a cloth is laid. */
export const HOVER = 0.36;
/** Seconds after a yank until the coin starts to lean. */
export const TIRES = 1.2;
/** Seconds a verdict stays after the coin has fallen. */
export const LINGERS = 1.3;
/** Seconds after a yank by which its verdict is out, whatever the coin does. */
export const SUSPENSE = 4.4;
/** So fast a pull by the reader's own hand, in metres per second, leaves the coin spinning on. */
export const CLEAN = 11;
/** The share of the drop in which they come down, before they are let go. */
export const DOWN = 0.62;
