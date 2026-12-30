// The way the cat goes: a curve its chest leads along and the rest of it follows, so a body half
// through a gutter bends exactly where the front half went

/** A point of the way: where the floor is under it, and whether there is one. */
export interface Knot {
  readonly x: number;
  readonly y: number;
  readonly z: number;
  /** 1 on a floor, 0 in the air. */
  readonly ground: number;
}

/** Length between the points a curve is kept as, and how much of it stays behind the cat. */
const STEP = 0.03;
const KEPT = 7;

const spline = (a: number, b: number, c: number, e: number, t: number) =>
  0.5 *
  (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - e) * t * t + (3 * b - a - 3 * c + e) * t ** 3);

export function createTrail(start: Knot, heading: number) {
  let knots: (Knot & { readonly s: number })[] = [];
  const lay = (at: Knot, way: number) => {
    knots = [
      { ...at, x: at.x - way * 3, s: -3 },
      { ...at, s: 0 },
    ];
  };
  lay(start, heading);

  const push = (next: Knot) => {
    const last = knots[knots.length - 1]!;
    const s = last.s + Math.hypot(next.x - last.x, next.y - last.y, next.z - last.z);
    if (s - last.s > 1e-4) knots.push({ ...next, s });
  };

  return {
    /** Length from the start to the end of the way. */
    get end() {
      return knots[knots.length - 1]!.s;
    },
    get last(): Knot {
      return knots[knots.length - 1]!;
    },
    /** Starts over at a place, with a straight way behind it. */
    lay,

    /** Goes on through `points` in a smooth curve. */
    extend(points: readonly Knot[]) {
      const [before, from] = [knots[knots.length - 2]!, knots[knots.length - 1]!];
      const all = [before, from, ...points, points[points.length - 1]!];
      for (let i = 1; i < all.length - 2; i++) {
        const [a, b, c, e] = [all[i - 1]!, all[i]!, all[i + 1]!, all[i + 2]!];
        const pieces = Math.ceil(Math.hypot(c.x - b.x, c.y - b.y, c.z - b.z) / STEP);
        for (let k = 1; k <= pieces; k++) {
          const t = k / pieces;
          push({
            x: spline(a.x, b.x, c.x, e.x, t),
            y: spline(a.y, b.y, c.y, e.y, t),
            z: spline(a.z, b.z, c.z, e.z, t),
            ground: b.ground + (c.ground - b.ground) * t,
          });
        }
      }
      const oldest = this.end - KEPT - 3;
      const first = knots.findIndex(({ s }) => s > oldest);
      if (first > 1) knots = knots.slice(first - 1);
    },

    /** The point `s` along the way. */
    at(s: number): Knot {
      let low = 0;
      let high = knots.length - 1;
      while (high - low > 1) {
        const middle = (low + high) >> 1;
        if (knots[middle]!.s <= s) low = middle;
        else high = middle;
      }
      const [a, b] = [knots[low]!, knots[high]!];
      const t = Math.max(-20, Math.min(1, (s - a.s) / (b.s - a.s)));
      return {
        x: a.x + (b.x - a.x) * t,
        y: a.y + (b.y - a.y) * t,
        z: a.z + (b.z - a.z) * t,
        ground: Math.max(0, Math.min(1, a.ground + (b.ground - a.ground) * Math.max(0, t))),
      };
    },
  };
}
