// What the sculpture looks like. A stone may stand anywhere along its ray, so each form only
// says how far along; the shadow is the same for all

type Along = (x: number, y: number, step: number) => number;

/** Shares of the way from the sun to the wall that stones stay within. */
export interface Reach {
  readonly near: number;
  readonly far: number;
  /** How much nearer the sun the lowest stones stay, so none hangs in front of the time. */
  readonly lower: number;
}

/** The share a stone of `form` hangs at. `x`, `y` and `step` are what the form takes. */
export function shareOf(form: Form, reach: Reach, x: number, y: number, step: number): number {
  const { near, far, lower } = reach;
  const t = Math.min(Math.max(FORMS[form](x, y, step), 0), 1);
  return near + (far - lower * (0.5 - 0.5 * y) - near) * t;
}

/**
 * Each form's place in reach of a stone, from 0 at its near end to 1, from its shadow's middle, `x` and `y` from -1 to 1
 * across the time and up it, and its `step` from -1 to 1 among its neighbours.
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
