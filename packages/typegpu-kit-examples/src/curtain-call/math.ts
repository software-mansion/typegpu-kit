/** `value`, kept from `low` to `high`. */
export const between = (value: number, low: number, high: number) =>
  Math.min(high, Math.max(low, value));

/** `t` from 0 to 1, starting and stopping gently. */
export const eased = (t: number) => t * t * (3 - 2 * t);
