// Ways from one number to another

/** Evenly from `a` to `b`. */
export const mix = (a: number, b: number, t: number) => a + (b - a) * t;

/** From `a` to `b` by equal ratios, both over 0. */
export const scaled = (a: number, b: number, t: number) =>
  Math.exp(mix(Math.log(a), Math.log(b), t));

/** 0 up to `from` and 1 past `to`, smoothly between. */
export const ramp = (from: number, to: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - from) / (to - from)));
  return t * t * (3 - 2 * t);
};
