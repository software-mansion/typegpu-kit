// The three pieces of the collection, cut and sewn: each starts at the neck, spreads over the
// shoulders in one yoke, and parts into a body and two sleeves, as a raglan jumper is knitted

import { vec3, type Vec3 } from 'math';
import { restDistance, type BoneName } from './body.ts';
import { createTailor, PART, type Pattern, type Tailor } from './pattern.ts';

const TAU = Math.PI * 2;
const DEGREES = Math.PI / 180;
/** Columns across the front and the back, over each sleeve, and under each arm. */
const [FRONT, SLEEVE, UNDER] = [40, 28, 8];

const TORSO: readonly BoneName[] = ['pelvis', 'spine', 'chest'];
const ARMS = {
  L: ['chest', 'upperArmL', 'forearmL'],
  R: ['chest', 'upperArmR', 'forearmR'],
} as const satisfies Record<string, readonly BoneName[]>;
const LEGS = {
  L: ['pelvis', 'thighL', 'shinL'],
  R: ['pelvis', 'thighR', 'shinR'],
} as const satisfies Record<string, readonly BoneName[]>;

const mix = (a: number, b: number, t: number) => a + (b - a) * t;
const smooth = (a: number, b: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};
const range = <T>(n: number, of: (i: number) => T) => Array.from({ length: n }, (_, i) => of(i));

const out = vec3.create();
/** Moves `at` to `lift` from the body, wholly from inside and by `pull` from outside. */
const settle = (at: Vec3, lift: number, pull: number) => {
  const gap = lift - restDistance(at, out);
  vec3.scaleAndAdd(at, at, out, gap > 0 ? gap : gap * pull);
};

interface YokeCut {
  /** Metres it lies off the body. */
  readonly lift: number;
  /** The neck's radius across and its height, and how far it dips in front. */
  readonly neck: { readonly wide: number; readonly deep: number; readonly y: number; readonly dip: number };
  /** The sleeve's radius where it starts. */
  readonly arm: number;
  readonly rows: number;
  /** The height the body parts from the sleeves. */
  readonly y: number;
  readonly ease: number;
  /** Leaves the front open, each side reaching `open` radians past its middle. */
  readonly open?: number;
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

/** Sews the yoke, and returns the rings the body and the sleeves go on from. */
function yoke(tailor: Tailor, cut: YokeCut) {
  const { lift, neck, rows, y } = cut;
  const open = cut.open !== undefined;
  // Columns run from the wearer's left round the front to their right, then round the back
  const columns: { theta: number; end: Vec3; limb: readonly BoneName[] }[] = [];
  const torso = (theta: number): Vec3 => [0.17 * Math.cos(theta), y, 0.13 * Math.sin(theta)];
  const spread = (i: number, n: number, from: number, to: number) => mix(from, to, (i + 0.5) / n);
  const front = (i: number) => {
    const theta = spread(i, FRONT, 25, 155) * DEGREES;
    columns.push({ theta, end: torso(spread(i, FRONT, 32, 148) * DEGREES), limb: TORSO });
  };
  const sleeve = (side: 1 | -1) => {
    for (let i = 0; i < SLEEVE; i++) {
      const theta = side < 0 ? spread(i, SLEEVE, 155, 205) : spread(i, SLEEVE, 335, 385);
      const angle = spread(i, SLEEVE, OVER, -OVER) * (side < 0 ? 1 : -1);
      const end = roundArm(side, ARMHOLE, angle, cut.arm);
      columns.push({ theta: theta * DEGREES, end, limb: side < 0 ? ARMS.R : ARMS.L });
    }
  };
  if (open) for (let i = FRONT / 2; i < FRONT; i++) front(i);
  else for (let i = 0; i < FRONT; i++) front(i);
  sleeve(-1);
  for (let i = 0; i < FRONT; i++) {
    const theta = spread(i, FRONT, 205, 335) * DEGREES;
    columns.push({ theta, end: torso(spread(i, FRONT, 212, 328) * DEGREES), limb: TORSO });
  }
  sleeve(1);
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
  // Draws the neckline into one smooth curve
  for (let pass = 0; pass < 0; pass++) {
    const row = grid[0]!;
    row.forEach((at, c) => {
      if (open && (c === 0 || c === count - 1)) return;
      const middle = vec3.lerp(
        vec3.create(),
        row[(c + count - 1) % count]!,
        row[(c + 1) % count]!,
        0.5,
      );
      vec3.lerp(at, at, middle, 0.7);
      settle(at, lift, 0.2);
    });
  }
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
  const points = grid.map((row) =>
    row.map((at, c) => tailor.point(at, lift, columns[c]!.limb)),
  );
  return { points, count };
}

/** The ring under the yoke that goes on as the body, and the points under each arm. */
function part(tailor: Tailor, last: readonly number[], cut: YokeCut) {
  const open = cut.open !== undefined;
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
      { side: -1 as const, ring: [...armR, ...underR.slice().reverse()] },
      { side: 1 as const, ring: [...armL, ...underL.slice().reverse()] },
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

function sleeve(tailor: Tailor, side: 1 | -1, ring: readonly number[], cut: SleeveCut) {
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
  hold(tailor, grid.slice(-2), 0.6);
  tailor.panel({
    rows: grid,
    closed: true,
    girth: (r) => cut.girth(r / rows),
    drop: () => step * cut.ease,
    part: (r) => (r >= rows - cut.cuff ? (cut.cuffPart ?? PART.rib) : PART.main),
  });
  return grid;
}

/** Keeps rows where they were fitted, as elastic would. */
const hold = (tailor: Tailor, rows: readonly (readonly number[])[], firmly: number) => {
  for (const i of rows.flat()) tailor.held[i] = firmly;
};
const columnOf = (rows: readonly (readonly number[])[], c: number) => rows.map((row) => row[c]!);

/** Threads down every column, from the neck on through the panels it runs into. */
function warps(tailor: Tailor, chains: readonly (readonly number[])[]) {
  for (const chain of chains) tailor.along(chain, false, [2, 5, 12]);
}

/** Folds round a skirt as it is fitted. */
const PLEATS = 13;
/** How deep `PLEATS` folds round a circle of radius `radius` take up a cloth `girth` long. */
function pleat(radius: number, girth: number) {
  let [low, high] = [0, radius * 0.9];
  for (let i = 0; i < 20; i++) {
    const deep = (low + high) / 2;
    let length = 0;
    for (let k = 0; k < 32; k++) {
      const turn = (k / 32) * TAU;
      const slope = deep * PLEATS * Math.sin(turn);
      length += (Math.hypot(radius + deep * Math.cos(turn), slope) * TAU) / 32;
    }
    if (length < girth) low = deep;
    else high = deep;
  }
  return low;
}

/**
 * A dress in one piece: a fitted bodice, long full sleeves gathered into cuffs, and a skirt cut
 * nearly as a circle, gathered into the waist with twice the bodice's threads.
 */
function dress(): Pattern {
  const tailor = createTailor();
  const cut: YokeCut = {
    lift: 0.007,
    neck: { wide: 0.112, deep: 0.085, y: 1.49, dip: 0.105 },
    arm: 0.068,
    rows: 16,
    y: 1.31,
    ease: 1.03,
  };
  const top = yoke(tailor, cut);
  tailor.panel({
    rows: top.points,
    closed: true,
    ease: cut.ease,
    part: (r) => (r < 1 ? PART.trim : PART.main),
  });
  hold(tailor, top.points.slice(0, 2), 1);
  const { body, sleeves } = part(tailor, top.points.at(-1)!, cut);

  const waist = 1.085;
  const bodice = [body];
  const ROWS = 22;
  for (let r = 1; r <= ROWS; r++) {
    const y = mix(cut.y, waist, r / ROWS);
    bodice.push(
      body.map((_, c) => {
        const theta = (32 + (c * 360) / body.length + 1.5) * DEGREES;
        const at: Vec3 = [0.17 * Math.cos(theta), y, 0.12 * Math.sin(theta)];
        settle(at, cut.lift, 1);
        return tailor.point(at, cut.lift, TORSO);
      }),
    );
  }
  tailor.panel({
    rows: bodice,
    closed: true,
    ease: 1,
    part: (r) => (r >= ROWS - 3 ? PART.trim : PART.main),
  });

  hold(tailor, bodice.slice(-2), 0.7);
  // The waist's points, and a new one between each two
  const line = bodice.at(-1)!;
  const gathered = line.flatMap((a, c) => {
    const b = line[(c + 1) % line.length]!;
    const between = vec3.lerp(vec3.create(), tailor.worn[a]!, tailor.worn[b]!, 0.5);
    const i = tailor.point(between, cut.lift, TORSO);
    tailor.gusset(a, b, i);
    return [a, i];
  });
  const LENGTH = 0.86;
  const DOWN = 60;
  const girth = (r: number) => 0.74 + TAU * 0.8 * (r / DOWN) * LENGTH;
  const skirt = [
    gathered,
    ...range(DOWN, (k) => {
      const s = ((k + 1) / DOWN) * LENGTH;
      const cone = 0.13 + s * 0.3;
      const deep = pleat(cone, girth(k + 1));
      return gathered.map((i, c) => {
        const start = tailor.worn[i]!;
        const away = Math.hypot(start[0], start[2]);
        const turn = (c / gathered.length) * TAU;
        const flare = 1 + (s * 0.3 + deep * Math.cos(turn * PLEATS)) / away;
        const at: Vec3 = [start[0] * flare, waist - s * 0.94, start[2] * flare];
        settle(at, cut.lift, 0);
        return tailor.point(at, cut.lift, ['pelvis', 'spine', 'thighL', 'thighR', 'shinL', 'shinR']);
      });
    }),
  ];
  tailor.panel({
    rows: skirt,
    closed: true,
    girth,
    drop: () => LENGTH / DOWN,
  });

  const arms = sleeves.map(({ side, ring }) =>
    sleeve(tailor, side, ring, {
      length: 0.45,
      rows: 42,
      lift: cut.lift,
      ease: 1.1,
      cuff: 4,
      cuffPart: PART.trim,
      girth: (t) => (t > 0.9 ? 0.215 : mix(0.44, 0.62, smooth(0.1, 0.8, t))),
      worn: (t) => (t > 0.9 ? 0.036 : mix(0.068, 0.075, t)),
    }),
  );

  warps(tailor, [
    ...body.map((_, c) => {
      const down = [...columnOf(bodice, c), ...columnOf(skirt, c * 2).slice(1)];
      const over = top.points[0]!.length;
      const above = top.points.at(-1)!.indexOf(body[c]!);
      return above < 0 || above >= over ? down : [...columnOf(top.points, above).slice(0, -1), ...down];
    }),
    ...gathered.flatMap((_, c) => (c % 2 ? [columnOf(skirt, c)] : [])),
    ...arms.flatMap((rows) =>
      rows[0]!.map((first, c) => {
        const above = top.points.at(-1)!.indexOf(first);
        const down = columnOf(rows, c);
        return above < 0 ? down : [...columnOf(top.points, above).slice(0, -1), ...down];
      }),
    ),
  ]);
  return tailor.finish();
}

export const GARMENTS = { dress } as const;
export type GarmentName = keyof typeof GARMENTS;
export { LEGS };
