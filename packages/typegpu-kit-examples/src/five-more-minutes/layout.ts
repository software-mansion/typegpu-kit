import { d } from 'typegpu';

/** Particles along the duvet's width and length, one more than its rows of quilting need. */
export const ACROSS = 129;
export const ALONG = 113;
/** Particles from one line of stitching to the next. */
export const CELL = 16;
/** Metres between neighbouring particles at rest. */
export const SPACING = 0.0212;
/** Particles in one layer of fabric. The top layer comes first, then the lining. */
export const LAYER = ACROSS * ALONG;
export const PARTICLES = LAYER * 2;
/** The duvet's width and length laid flat, in metres. */
export const WIDTH = (ACROSS - 1) * SPACING;
export const LENGTH = (ALONG - 1) * SPACING;
/** World z of the hem at the pillow, before the duvet settles. The bed runs along z, feet at +z. */
export const HEM = -0.6;

/** The mattress: its top is at y = 0. */
export const BED = {
  middle: d.vec3f(0, -0.2, 0),
  half: d.vec3f(1.02, 0.2, 1.2),
  rounding: 0.1,
};
export const FLOOR = -0.62;
/** World z of the wall behind the headboard. */
export const WALL = -1.62;

/** The round body of the sleeper: its radius, half thickness and rim, in metres. */
export const DISC = { radius: 0.37, half: 0.14, rounding: 0.07 };
/** Round cones the duvet lies on besides the disc. */
export const LIMBS = 10;

/** Capsule with a radius at either end. */
export const Limb = d.struct({ a: d.vec4f, b: d.vec4f });

/** What the duvet lies on at one moment. */
export const Body = d.struct({
  /** The disc's centre, and how far its surface is puffed up. */
  middle: d.vec4f,
  /** The disc's axis, a unit vector out of the dial. */
  axis: d.vec4f,
  limbs: d.arrayOf(Limb, LIMBS),
});

/** Patches sewn on the duvet: centre and half size in metres on the fabric from its top left. */
export const PATCHES = {
  snooze: { x: WIDTH * 0.5 - 0.47, y: LENGTH * 0.6, halfX: 0.4, halfY: 0.155 },
  stop: { x: WIDTH * 0.5 + 0.47, y: LENGTH * 0.6, halfX: 0.4, halfY: 0.155 },
} as const;

/** The embroidered name of the morning: its middle, width and height on the fabric, in metres. */
export const NAME = { x: WIDTH / 2, y: LENGTH * 0.4, width: 1.25, height: 0.2 };
