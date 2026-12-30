// What the sculpture looks like. A stone may stand anywhere along its ray, so each form only
// says how far along; the shadow is the same for all

type Along = (x: number, y: number, step: number) => number;

/**
 * How far along its ray a stone hangs in each form, from 0 at the end near the sun to 1 at the far
 * one. `x` and `y` are its shadow's place, from -1 to 1 across the time and up it, and `step` is
 * its place among its neighbours, from -1 to 1.
 */
export const FORMS = {
  /** A band that swings to the sun and back. */
  ribbon: (x, y, step) => 0.5 + 0.34 * Math.sin(x * 3.6 + y * 1.4) + 0.2 * step,
  /** A stair that winds once round an empty middle. */
  spiral: (x, y, step) => 0.5 + (Math.atan2(y * 2.6, x) / Math.PI) * 0.42 + 0.14 * step,
  /** A tight knot, close to the sun. */
  knot: (x, _y, step) => 0.12 + 0.16 * Math.abs(x) + 0.14 * step,
  /** Two halves far apart. */
  split: (x, _y, step) => (x < 0 ? 0.14 : 0.84) + 0.16 * step,
} satisfies Record<string, Along>;

export type Form = keyof typeof FORMS;
