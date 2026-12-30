/** Eases from 0 to 1 as `t` goes `from` one time `to` another. */
export const smooth = (from: number, to: number, t: number) => {
  const s = Math.min(1, Math.max(0, (t - from) / (to - from)));
  return s * s * (3 - 2 * s);
};
export const mix = (from: number, to: number, t: number) => from + (to - from) * t;
/** Rises to 1 over `rise` seconds and falls back over `fall`. */
export const bump = (t: number, rise: number, fall: number) =>
  t <= 0 || t >= rise + fall ? 0 : t < rise ? smooth(0, rise, t) : 1 - smooth(rise, rise + fall, t);
