// What the capitals are drawn from: whether a point is inked by a stem, a hairline, a slab serif or a
// bowl of the newspaper's fat face

/** Whether a point of the letter is inked. Capitals stand from y = 0 to 1. */
export type Shape = (x: number, y: number) => boolean;

/** Widths of a stem, a hairline and a light stem, and how far a serif reaches past its stem. */
export const STEM = 0.235;
export const HAIR = 0.075;
export const LIGHT = 0.1;
export const REACH = 0.075;
/** How far a round letter goes past the line. */
export const OVER = 0.015;
export const rect =
  (x0: number, y0: number, x1: number, y1: number): Shape =>
  (x, y) =>
    x >= x0 && x <= x1 && y >= y0 && y <= y1;

export const ellipse =
  (cx: number, cy: number, rx: number, ry: number): Shape =>
  (x, y) =>
    ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1;

export const any =
  (...shapes: readonly Shape[]): Shape =>
  (x, y) =>
    shapes.some((shape) => shape(x, y));

export const both =
  (a: Shape, b: Shape): Shape =>
  (x, y) =>
    a(x, y) && b(x, y);

export const less =
  (a: Shape, ...cut: readonly Shape[]): Shape =>
  (x, y) =>
    a(x, y) && !cut.some((shape) => shape(x, y));

/** A bar whose ends are level, from `x0` to `x1` at `y0`, to `x2` to `x3` at `y1`. */
export const slant =
  (y0: number, x0: number, x1: number, y1: number, x2: number, x3: number): Shape =>
  (x, y) => {
    const t = (y - y0) / (y1 - y0);
    return t >= 0 && t <= 1 && x >= x0 + (x2 - x0) * t && x <= x1 + (x3 - x1) * t;
  };

/** A stroke along a smooth curve through `points`, each with its width there. */
export const stroke = (
  points: readonly (readonly [x: number, y: number, width: number])[],
): Shape => {
  const dots: [number, number, number][] = [];
  const at = (i: number) => points[Math.min(Math.max(i, 0), points.length - 1)]!;
  for (let i = 0; i + 1 < points.length; i++) {
    for (let k = 0; k <= 24; k++) {
      const t = k / 24;
      const [a, b, c, e] = [at(i - 1), at(i), at(i + 1), at(i + 2)];
      const mix = (axis: 0 | 1 | 2) =>
        b[axis] +
        0.5 *
          t *
          (c[axis] -
            a[axis] +
            t *
              (2 * a[axis] -
                5 * b[axis] +
                4 * c[axis] -
                e[axis] +
                t * (3 * (b[axis] - c[axis]) + e[axis] - a[axis])));
      dots.push([mix(0), mix(1), (mix(2) / 2) ** 2]);
    }
  }
  return (x, y) => dots.some(([px, py, r]) => (x - px) ** 2 + (y - py) ** 2 <= r);
};

/** A serif under or over a stem from `x0` to `x1`, with soft brackets into it. */
export const serif = (x0: number, x1: number, top: boolean, left = REACH, right = REACH): Shape => {
  const slab = top
    ? rect(x0 - left, 1 - HAIR, x1 + right, 1)
    : rect(x0 - left, 0, x1 + right, HAIR);
  const bracket = 0.055;
  const level = (y: number) => (top ? 1 - HAIR - y : y - HAIR);
  return any(slab, (x, y) => {
    const up = level(y);
    if (up < 0 || up > bracket) return false;
    const spread = bracket - Math.sqrt(bracket ** 2 - (bracket - up) ** 2);
    return x >= x0 - Math.min(spread, left) && x <= x1 + Math.min(spread, right);
  });
};

export const stem = (x0: number, width = STEM, left = REACH, right = REACH): Shape =>
  any(
    rect(x0, 0, x0 + width, 1),
    serif(x0, x0 + width, true, left, right),
    serif(x0, x0 + width, false, left, right),
  );

/** A bowl from a stem's edge at `x0` round to `x1`, hairline above and below. */
export const bowl = (x0: number, x1: number, y0: number, y1: number, thick = STEM): Shape => {
  const [middle, half] = [(y0 + y1) / 2, (y1 - y0) / 2];
  const bend = Math.min((x1 - x0) * 0.62, half * 1.05);
  const xm = x1 - bend;
  return less(
    any(rect(x0, y0, xm, y1), both(ellipse(xm, middle, bend, half), rect(xm, y0, x1, y1))),
    rect(x0, y0 + HAIR, xm, y1 - HAIR),
    both(
      ellipse(xm, middle, Math.max(bend - thick, 0.02), half - HAIR),
      rect(xm - 0.01, y0, x1, y1),
    ),
  );
};

/** A ring, thick at its sides and thin above and below. */
export const ring = (width: number, thick = STEM): Shape =>
  less(
    ellipse(width / 2, 0.5, width / 2, 0.5 + OVER),
    ellipse(width / 2, 0.5, width / 2 - thick, 0.5 + OVER - HAIR * 0.8),
  );

/** The arms' ends: a beak down from the top at `x`, or up from the line. */
export const beak = (x: number, top: boolean, tall = 0.26): Shape =>
  top ? slant(1 - tall, x - 0.045, x, 1, x - 0.15, x) : slant(0, x - 0.15, x, tall, x - 0.045, x);

export const arms = (x0: number, wide: number, bottom: boolean): Shape => {
  const middle = any(
    rect(x0 + STEM, 0.48, x0 + STEM + 0.2, 0.48 + HAIR),
    rect(x0 + STEM + 0.16, 0.38, x0 + STEM + 0.23, 0.655),
  );
  const top = any(rect(x0, 1 - HAIR, wide, 1), beak(wide, true));
  return bottom
    ? any(top, middle, rect(x0, 0, wide + 0.03, HAIR), beak(wide + 0.03, false, 0.3))
    : any(top, middle);
};
