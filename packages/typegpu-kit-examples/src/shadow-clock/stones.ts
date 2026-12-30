// A stone for each piece of a digit: a closed, faceted solid whose outline, seen from the sun's
// home, is exactly that piece. Plain numbers, without a GPU

import type { Piece, Point } from './digits.ts';

export type Vec3 = readonly [x: number, y: number, z: number];

/** Corners round a stone's outline, and on the flat face towards the sun and the one behind. */
export const RING = 8;
export const CORNERS = 3 * RING;

/** Thickness of a stone along the light, in world units, thinnest and thickest. */
const THICK = [0.1, 0.24] as const;
/** Half the thickness of a round stone, at most. */
const DISC = 0.045;
/** How far the outline's corners stray along their rays, in thicknesses. */
const STRAY = 0.5;
/** Steepest slope of a stone's faces across the light. */
const SLOPE = 0.75;
/** How far in from the outline the flat faces' corners sit, as shares of the way out. */
const FACE = [0.5, 0.86] as const;

/** The corners of a stone's triangles: a bevel and a fan on each side of the outline. */
export const TRIANGLES: readonly number[] = /* @__PURE__ */ (() => {
  const corners: number[] = [];
  for (const [side, turned] of [
    [RING, false],
    [2 * RING, true],
  ] as const) {
    const push = (a: number, b: number, c: number) =>
      corners.push(...(turned ? [a, c, b] : [a, b, c]));
    for (let i = 0; i < RING; i++) {
      const next = (i + 1) % RING;
      push(i, next, side + next);
      push(i, side + next, side + i);
      if (i > 0 && next > 0) push(side, side + i, side + next);
    }
  }
  return corners;
})();

/** Repeatable random numbers from 0 to 1, so a sculpture's seed gives one sculpture. */
export function randomFrom(seed: number): () => number {
  let state = (seed * 7919 + 104_729) % 2_147_483_647;
  const next = () => (state = (state * 48_271) % 2_147_483_647) / 2_147_483_647;
  next();
  return next;
}

/**
 * `RING` points round a piece, in order: its corners, and points on its longest edges. They are the
 * same for a piece each time, so a stone that slides keeps every corner on its ray.
 */
function outline(piece: Piece): Point[] {
  const random = randomFrom(piece.length);
  const points = [...piece];
  while (points.length < RING) {
    const lengths = points.map((from, i) => {
      const to = points[(i + 1) % points.length]!;
      return Math.hypot(to[0] - from[0], to[1] - from[1]);
    });
    const i = lengths.indexOf(Math.max(...lengths));
    const [from, to] = [points[i]!, points[(i + 1) % points.length]!];
    const t = 0.35 + 0.3 * random();
    points.splice(i + 1, 0, [from[0] + (to[0] - from[0]) * t, from[1] + (to[1] - from[1]) * t]);
  }
  return points;
}

/** The middle of the box round a piece. */
export const middleOf = (piece: Piece): Point => {
  const across = piece.map(([x]) => x);
  const up = piece.map(([, y]) => y);
  return [(Math.min(...across) + Math.max(...across)) / 2, (Math.min(...up) + Math.max(...up)) / 2];
};

/**
 * Cuts the stone of `piece`, a shape on the wall z = 0, `share` of the way from the `sun` to the
 * wall. Each corner lies on the ray from the sun to a point of the piece, the outline's on its
 * edge, so the shadow is the piece whatever the depths. Writes the corners as `vec4f`s from
 * `at` in `out`, about the stone's middle, which it returns. A `round` stone is a disc parallel to
 * the wall, so turning it by a corner about z leaves its shadow alone.
 */
export function carve(
  piece: Piece,
  sun: Vec3,
  share: number,
  random: () => number,
  out: Float32Array,
  at: number,
  round = false,
): Vec3 {
  const ring = outline(piece);
  const middle = middleOf(piece);
  const [mx, my] = middle;
  const reach = Math.hypot(mx - sun[0], my - sun[1], sun[2]);
  // A plane across the rays is linear in the inverse of the share along them, so the flat faces
  // stay flat however they lean
  const inverse = 1 / share;
  const lean = () => ((random() - 0.5) * 2 * SLOPE) / (reach * share);
  const thick = (THICK[0] + (THICK[1] - THICK[0]) * random()) / (reach * share * share);
  const tilt = [lean(), lean()] as const;
  const center: Vec3 = [
    sun[0] + (mx - sun[0]) * share,
    sun[1] + (my - sun[1]) * share,
    sun[2] - sun[2] * share,
  ];

  const put = (corner: number, x: number, y: number, depth: number) => {
    const k = 1 / (inverse + depth);
    const o = at + corner * 4;
    out[o] = sun[0] + (x - sun[0]) * k - center[0];
    out[o + 1] = sun[1] + (y - sun[1]) * k - center[1];
    out[o + 2] = sun[2] - sun[2] * k - center[2];
    out[o + 3] = 1;
  };

  if (round) {
    // Thin enough that its faces cast inside its rim, however it is turned
    const size = Math.max(...ring.map(([, y]) => y)) - my;
    const slant = Math.hypot(mx - sun[0], my - sun[1]) / sun[2];
    const half = Math.min(DISC, (0.33 * size * share) / slant);
    for (const [side, inset, z] of [
      [0, 1, 0],
      [RING, 0.55, half],
      [2 * RING, 0.55, -half],
    ] as const) {
      ring.forEach(([x, y], i) => {
        const o = at + (side + i) * 4;
        out[o] = (x - mx) * share * inset;
        out[o + 1] = (y - my) * share * inset;
        out[o + 2] = z;
        out[o + 3] = 1;
      });
    }
    return center;
  }

  ring.forEach(([x, y], i) => {
    const stray = (i % 2 ? 1 : -1) * random() * STRAY * thick;
    put(i, x, y, (x - mx) * tilt[0] + (y - my) * tilt[1] + stray);
  });
  for (const [side, towards] of [
    [RING, 1],
    [2 * RING, -1],
  ] as const) {
    const own = [tilt[0] + lean() * 0.35, tilt[1] + lean() * 0.35] as const;
    ring.forEach(([x, y], i) => {
      const inset = FACE[0] + (FACE[1] - FACE[0]) * random();
      const px = (x - mx) * inset;
      const py = (y - my) * inset;
      put(side + i, mx + px, my + py, px * own[0] + py * own[1] + towards * thick);
    });
  }
  return center;
}
