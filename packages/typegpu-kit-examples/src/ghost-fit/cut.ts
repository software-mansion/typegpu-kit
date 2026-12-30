// How every garment is cut: from the neck it spreads over the shoulders in one yoke, then parts into
// a body and two sleeves, as a raglan jumper is knitted

import { vec3, type Vec3 } from 'math';
import { restDistance, type BoneName } from './body.ts';
import { PART, type Tailor } from './pattern.ts';

export const TAU = Math.PI * 2;
export const DEGREES = Math.PI / 180;
/** Columns across the front and the back. */
export const FRONT = 40;
/** Columns over each sleeve, and under each arm. */
export const SLEEVE = 28;
const UNDER = 8;

export const TORSO: readonly BoneName[] = ['pelvis', 'spine', 'chest'];
const ARMS = {
  L: ['chest', 'upperArmL', 'forearmL'],
  R: ['chest', 'upperArmR', 'forearmR'],
} as const satisfies Record<string, readonly BoneName[]>;
export const mix = (a: number, b: number, t: number) => a + (b - a) * t;
export const smooth = (a: number, b: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};
export const backwards = <T>(list: readonly T[]) => list.map((_, i) => list[list.length - 1 - i]!);
export const range = <T>(n: number, of: (i: number) => T) =>
  Array.from({ length: n }, (_, i) => of(i));

const out = vec3.create();
/** Moves `at` to `lift` from the body, wholly from inside and by `pull` from outside. */
export const settle = (at: Vec3, lift: number, pull: number) => {
  const gap = lift - restDistance(at, out);
  vec3.scaleAndAdd(at, at, out, gap > 0 ? gap : gap * pull);
};

export interface YokeCut {
  /** Metres it lies off the body. */
  readonly lift: number;
  /** The neck's radius across and its height, and how far it dips in front. */
  readonly neck: {
    readonly wide: number;
    readonly deep: number;
    readonly y: number;
    readonly dip: number;
  };
  /** The sleeve's radius where it starts. */
  readonly arm: number;
  readonly rows: number;
  /** The height the body parts from the sleeves. */
  readonly y: number;
  readonly ease: number;
  /** Leaves the front open. */
  readonly open?: boolean;
}

/** The sleeve's axis at rest, a unit vector, and its way up. */
const axis = (side: 1 | -1): Vec3 => [side * Math.SQRT1_2, -Math.SQRT1_2, 0];
const above = (side: 1 | -1): Vec3 => [side * Math.SQRT1_2, Math.SQRT1_2, 0];
/** A point round the arm, `along` it from the shoulder, `angle` from its top toward the front. */
const roundArm = (side: 1 | -1, along: number, angle: number, radius: number): Vec3 => {
  const up = above(side);
  const way = axis(side);
  const c = Math.cos(angle) * radius;
  return [
    side * 0.172 + way[0] * along + up[0] * c,
    1.42 + way[1] * along + up[1] * c,
    -0.01 + Math.sin(angle) * radius,
  ];
};
/** Where a sleeve starts along the arm. */
const ARMHOLE = 0.075;
/** Half the turn round the arm that the yoke covers; the rest is under the arm. */
const OVER = 140 * DEGREES;

const spread = (i: number, n: number, from: number, to: number) => mix(from, to, (i + 0.5) / n);

/** Sews the yoke, and returns the rings the body and the sleeves go on from. */
export function yoke(tailor: Tailor, cut: YokeCut) {
  const { lift, neck, rows, y } = cut;
  const open = cut.open === true;
  // Columns run from the wearer's left round the front to their right, then round the back
  const columns: { theta: number; end: Vec3; limb: readonly BoneName[] }[] = [];
  const torso = (theta: number): Vec3 => [0.17 * Math.cos(theta), y, 0.13 * Math.sin(theta)];
  const front = (i: number) => {
    const theta = spread(i, FRONT, 25, 155) * DEGREES;
    columns.push({ theta, end: torso(spread(i, FRONT, 32, 148) * DEGREES), limb: TORSO });
  };
  const shoulder = (side: 1 | -1) => {
    for (let i = 0; i < SLEEVE; i++) {
      const theta = side < 0 ? spread(i, SLEEVE, 155, 205) : spread(i, SLEEVE, 335, 385);
      const angle = spread(i, SLEEVE, OVER, -OVER) * (side < 0 ? 1 : -1);
      const end = roundArm(side, ARMHOLE, angle, cut.arm);
      columns.push({ theta: theta * DEGREES, end, limb: side < 0 ? ARMS.R : ARMS.L });
    }
  };
  if (open) for (let i = FRONT / 2; i < FRONT; i++) front(i);
  else for (let i = 0; i < FRONT; i++) front(i);
  shoulder(-1);
  for (let i = 0; i < FRONT; i++) {
    const theta = spread(i, FRONT, 205, 335) * DEGREES;
    columns.push({ theta, end: torso(spread(i, FRONT, 212, 328) * DEGREES), limb: TORSO });
  }
  shoulder(1);
  if (open) for (let i = 0; i < FRONT / 2; i++) front(i);

  const count = columns.length;
  const grid = range(rows + 1, (r) =>
    columns.map(({ theta, end }): Vec3 => {
      const t = r / rows;
      const ahead = Math.max(0, Math.sin(theta)) ** 1.4;
      const start: Vec3 = [
        neck.wide * Math.cos(theta),
        neck.y - neck.dip * ahead,
        -0.015 + neck.deep * Math.sin(theta),
      ];
      const at = vec3.lerp(vec3.create(), start, end, t);
      at[1] += Math.sin(t * Math.PI) * 0.02;
      return at;
    }),
  );
  for (const at of grid.flat()) settle(at, lift, 1);
  // Evens the yoke out over the shoulders, so its threads lie smoothly
  for (let pass = 0; pass < 50; pass++) {
    for (let r = 1; r < rows; r++) {
      for (let c = 0; c < count; c++) {
        const at = grid[r]![c]!;
        const last = open ? count - 1 : count;
        const left = grid[r]![open ? Math.max(0, c - 1) : (c + count - 1) % count]!;
        const right = grid[r]![open ? Math.min(last, c + 1) : (c + 1) % count]!;
        for (let k = 0; k < 3; k++) {
          const middle = (left[k]! + right[k]! + grid[r - 1]![c]![k]! + grid[r + 1]![c]![k]!) / 4;
          at[k] = mix(at[k]!, middle, 0.6);
        }
        settle(at, lift, 0.5);
      }
    }
  }
  const points = grid.map((row) => row.map((at, c) => tailor.point(at, lift, columns[c]!.limb)));
  hold(tailor, points, 0.2);
  return { points, count };
}

/** The ring under the yoke that goes on as the body, and the points under each arm. */
export function part(tailor: Tailor, last: readonly number[], cut: YokeCut) {
  const open = cut.open === true;
  const half = open ? FRONT / 2 : FRONT;
  const under = (side: 1 | -1) =>
    range(UNDER, (i) => {
      const t = (i + 0.5) / UNDER;
      const turn = mix(OVER, TAU - OVER, t);
      const arm = roundArm(side, ARMHOLE, side < 0 ? turn : -turn, cut.arm);
      const theta = (side < 0 ? mix(148, 212, t) : mix(-32, 32, t)) * DEGREES;
      const torso: Vec3 = [0.17 * Math.cos(theta), cut.y, 0.13 * Math.sin(theta)];
      const at = vec3.lerp(vec3.create(), arm, torso, 0.5);
      settle(at, cut.lift, 0);
      return tailor.point(at, cut.lift, [...TORSO, side < 0 ? 'upperArmR' : 'upperArmL']);
    });
  const armR = last.slice(half, half + SLEEVE);
  const back = last.slice(half + SLEEVE, half + SLEEVE + FRONT);
  const armL = last.slice(half + SLEEVE + FRONT, half + SLEEVE * 2 + FRONT);
  const [underR, underL] = [under(-1), under(1)];
  // The corners where front, sleeve and underarm meet
  const front = last.slice(0, half);
  tailor.gusset(front.at(-1)!, armR[0]!, underR[0]!);
  tailor.gusset(armR.at(-1)!, back[0]!, underR.at(-1)!);
  tailor.gusset(back.at(-1)!, armL[0]!, underL[0]!);
  tailor.gusset(armL.at(-1)!, open ? last.at(-half)! : front[0]!, underL.at(-1)!);
  const body = open
    ? [...last.slice(0, half), ...underR, ...back, ...underL, ...last.slice(-half)]
    : [...last.slice(0, half), ...underR, ...back, ...underL];
  return {
    body,
    sleeves: [
      { side: -1 as const, ring: [...armR, ...backwards(underR)] },
      { side: 1 as const, ring: [...armL, ...backwards(underL)] },
    ],
  };
}

interface SleeveCut {
  readonly length: number;
  readonly rows: number;
  /** The cut's girth, and the radius as worn, `t` from the armhole at 0 to the wrist at 1. */
  readonly girth: (t: number) => number;
  readonly worn: (t: number) => number;
  readonly lift: number;
  /** Cut this much longer than the arm, so it gathers. */
  readonly ease: number;
  /** Rows of ribbed cuff at the end. */
  readonly cuff: number;
  readonly cuffPart?: typeof PART.rib | typeof PART.trim;
}

export function sleeve(tailor: Tailor, side: 1 | -1, ring: readonly number[], cut: SleeveCut) {
  const { length, rows, lift } = cut;
  const step = length / rows;
  const n = ring.length;
  const limb = side < 0 ? ARMS.R : ARMS.L;
  // Each point keeps the angle it starts at round the arm, evened out further down
  const from = ring.map((i) => {
    const at = vec3.sub(vec3.create(), tailor.worn[i]!, [side * 0.172, 1.42, -0.01]);
    return Math.atan2(at[2], vec3.dot(at, above(side)));
  });
  const grid = [
    [...ring],
    ...range(rows, (k) => {
      const t = (k + 1) / rows;
      const even = smooth(0, 0.25, t);
      return ring.map((_, c) => {
        const start = from[0]!;
        const regular = start + ((side < 0 ? -1 : 1) * TAU * c) / n;
        let own = from[c]!;
        own += Math.round((regular - own) / TAU) * TAU;
        const angle = mix(own, regular, even);
        const at = roundArm(side, ARMHOLE + (k + 1) * step, angle, cut.worn(t));
        settle(at, lift, 0);
        return tailor.point(at, lift, limb);
      });
    }),
  ];
  hold(tailor, grid.slice(1), 0.08);
  hold(tailor, grid.slice(-2), 0.6);
  tailor.panel({
    rows: grid,
    closed: true,
    tube: true,
    girth: (r) => cut.girth(r / rows),
    drop: () => step * cut.ease,
    part: (r) => (r >= rows - cut.cuff ? (cut.cuffPart ?? PART.rib) : PART.main),
  });
  return grid;
}

/** Lets rows hang clear of the arms, so that a hand on a hip does not catch them, `slip` over a slip. */
export const clear = (tailor: Tailor, rows: readonly (readonly number[])[], slip = false) => {
  for (const i of rows.flat()) tailor.clear[i] = slip ? 2 : 1;
};
/** Keeps rows near where they were fitted, from 1 as elastic would. */
export const hold = (tailor: Tailor, rows: readonly (readonly number[])[], firmly: number) => {
  for (const i of rows.flat()) tailor.held[i] = firmly;
};

type Grid = readonly (readonly number[])[];
/** Threads down every column, on through each panel sewn to the last row of the one before. */
export function warps(tailor: Tailor, panels: readonly Grid[]) {
  const ends = new Set(panels.flatMap((rows) => rows.at(-1)!));
  const down = (rows: Grid, c: number): number[] => {
    const column = rows.map((row) => row[c]!);
    const end = column.at(-1)!;
    for (const next of panels) {
      const on = next === rows ? -1 : next[0]!.indexOf(end);
      if (on >= 0) return [...column, ...down(next, on).slice(1)];
    }
    return column;
  };
  for (const rows of panels) {
    rows[0]!.forEach((first, c) => {
      if (!ends.has(first)) tailor.along(down(rows, c), false, [2, 5, 12], 0);
    });
  }
}
