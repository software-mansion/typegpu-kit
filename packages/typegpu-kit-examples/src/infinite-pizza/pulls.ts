// Slices on their way out: each lifts, trails its cheese, snaps free and flies off to somebody

import {
  apply,
  CIRCLE,
  compose,
  CORNER,
  invert,
  RADIUS,
  type Isometry,
  type Point,
  type Word,
} from './plane.ts';

/** Slices in the air at once, and cheese strings from each. */
export const PULLS = 5;
export const STRINGS = 6;
/** Seconds a slice hangs by its cheese, and in all. */
const SNAP = 1.5;
const LIFE = 2.6;
/** How far the slice's inside reaches on screen once lifted, in disk radii. */
const SIZE = 0.4;

/** Radians a slice flies clear of the words. */
const CLEAR = 0.95;

const mix = (a: number, b: number, t: number) => a + (b - a) * t;
const smooth = (t: number) => {
  const s = Math.min(Math.max(t, 0), 1);
  return s * s * (3 - 2 * s);
};
/** Settles at 1 after swinging a little past it. */
const spring = (t: number) => 1 - Math.exp(-5.5 * t) * Math.cos(9 * t);

/** The slice's middle, 0.406 from its corner, its corners and points along its three sides. */
const MIDDLE: Point = [0.406 * Math.cos(Math.PI / 8), 0.406 * Math.sin(Math.PI / 8)];
/** The direction of a point from the far side's circle. */
const angle = (at: Point) => Math.atan2(at[1] - CIRCLE[1], at[0] - CIRCLE[0]);
const CORNERS: readonly Point[] = [
  [0, 0],
  [CORNER, 0],
  [CORNER * Math.SQRT1_2, CORNER * Math.SQRT1_2],
];
const ROOTS: readonly Point[] = Array.from({ length: STRINGS }, (_, k) => {
  const side = k % 3;
  const t = 0.26 + 0.42 * Math.floor(k / 3) + 0.045 * side;
  if (side === 0) return [CORNER * t, 0];
  if (side === 1) return [CORNER * t * Math.SQRT1_2, CORNER * t * Math.SQRT1_2];
  // Round the far side's arc between the two corners
  const from = angle([CORNER, 0]);
  const to = angle([CORNER * Math.SQRT1_2, CORNER * Math.SQRT1_2]);
  const turn = from + (((to - from + 3 * Math.PI) % (2 * Math.PI)) - Math.PI) * t;
  return [CIRCLE[0] + RADIUS * Math.cos(turn), CIRCLE[1] + RADIUS * Math.sin(turn)];
});

export interface Pull {
  /** From the disk to the triangle, moving with the pizza. */
  map: Isometry;
  readonly word: Word;
  age: number;
  /** Where it flies, in radians. */
  readonly away: number;
  snapped: boolean;
}

/** A slice as drawn: moved from `anchor` by `shift`, scaled, turned, and `height` over the pizza. */
export interface Pose {
  readonly anchor: Point;
  readonly shift: Point;
  readonly scale: number;
  readonly turn: number;
  readonly height: number;
  /** The slice's reach from `anchor` in the pizza. */
  readonly size: number;
}

export const poseOf = ({ map, age, away }: Pull): Pose => {
  const back = invert(map);
  const anchor = apply(back, MIDDLE);
  const size = Math.max(
    ...CORNERS.map((corner) => {
      const [x, y] = apply(back, corner);
      return Math.hypot(x - anchor[0], y - anchor[1]);
    }),
    0.004,
  );
  const lifted = spring(age / 0.55);
  const left = Math.max(age - SNAP, 0) / (LIFE - SNAP);
  // It strains against the cheese, then goes
  const out = 0.62 * smooth(age / SNAP) + 3.1 * left * left;
  return {
    anchor,
    shift: [Math.cos(away) * out, Math.sin(away) * out],
    scale: mix(1, Math.max(SIZE / size, 1.12), smooth(age / 0.9) * 0.9) * (1 + 0.08 * (lifted - 1)),
    turn: 0.12 * Math.sin(age * 5) * smooth(age / 0.3) + left * 1.3,
    height: smooth(age / 0.5) + left,
    size: size * 1.35,
  };
};

/** Where a point of the disk goes with a posed slice. */
export const carried = ({ anchor, shift, scale, turn }: Pose, [x, y]: Point): Point => {
  const [dx, dy] = [(x - anchor[0]) * scale, (y - anchor[1]) * scale];
  const [c, s] = [Math.cos(turn), Math.sin(turn)];
  return [anchor[0] + shift[0] + dx * c - dy * s, anchor[1] + shift[1] + dx * s + dy * c];
};

/** A cheese string's ends on the hole and on the slice, and how much holds, 0 once snapped. */
export const stringsOf = (pull: Pull, pose: Pose) => {
  const back = invert(pull.map);
  return ROOTS.map((root, k) => {
    const from = apply(back, root);
    // They give way one after another
    const gives = SNAP * (0.74 + 0.3 * (((k * 5) % STRINGS) / (STRINGS - 1)));
    const to = carried(pose, from);
    const [dx, dy] = [to[0] - from[0], to[1] - from[1]];
    const run = Math.max(Math.hypot(dx, dy), 1e-3);
    // Only sideways, so a point of the string stays beside its place on the straight line
    const swing = 0.03 * Math.sin(pull.age * 9 + k * 2.4) * smooth(pull.age / 0.4);
    const by = swing + (0.035 * dx) / run;
    const bend: Point = [(-dy / run) * by, (dx / run) * by];
    return { from, to, bend, holds: 1 - smooth((pull.age - gives + 0.1) / 0.16) };
  });
};

export function createPulls(events: { readonly snap: () => void }) {
  const flying: Pull[] = [];
  return {
    flying,
    /** Takes a slice, with the words `words` radians round. The caller keeps to `PULLS` in the air. */
    add(map: Isometry, word: Word, words: number) {
      const [x, y] = apply(invert(map), MIDDLE);
      // Away from the middle, or up and to the right for a slice already there, and round the words
      const straight = Math.hypot(x, y) > 0.12 ? Math.atan2(y, x) : -0.8;
      const off = Math.atan2(Math.sin(straight - words), Math.cos(straight - words));
      const away = Math.abs(off) < CLEAR ? words + (off < 0 ? -CLEAR : CLEAR) : straight;
      flying.push({ map, word, age: 0, away, snapped: false });
    },
    update(dt: number, move: Isometry) {
      for (const pull of flying) {
        pull.map = compose(pull.map, move);
        pull.age += dt;
        if (pull.age > SNAP && !pull.snapped) {
          pull.snapped = true;
          events.snap();
        }
      }
      while (flying[0] && flying[0].age > LIFE) flying.shift();
    },
  };
}
