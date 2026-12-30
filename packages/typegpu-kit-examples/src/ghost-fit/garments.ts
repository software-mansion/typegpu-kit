// The three pieces of the collection, cut and sewn

import { vec3, type Vec3 } from 'math';
import type { BoneName } from './body.ts';
import {
  DEGREES,
  FRONT,
  hold,
  mix,
  part,
  range,
  settle,
  sleeve,
  smooth,
  TAU,
  TORSO,
  warps,
  yoke,
  type YokeCut,
} from './cut.ts';
import { createTailor, PART, type Pattern, type Tailor } from './pattern.ts';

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

  warps(tailor, [top.points, bodice, skirt, ...arms]);
  return tailor.finish();
}

/** Columns round the trousers' waist, and across the crotch from front to back. */
const [SEAT, CROTCH] = [104, 12];
const LEGS = {
  L: ['pelvis', 'thighL', 'shinL'],
  R: ['pelvis', 'thighR', 'shinR'],
} as const satisfies Record<string, readonly BoneName[]>;

/** Sews joggers: a waistband, a seat that parts at the crotch, and two legs gathered at the ankle. */
function joggers(tailor: Tailor) {
  const lift = 0.011;
  const [waist, crotch] = [1.05, 0.8];
  const ROWS = 20;
  const seat = range(ROWS + 1, (r) => {
    const t = r / ROWS;
    return range(SEAT, (c) => {
      const theta = ((c + 0.5) / SEAT) * TAU - TAU / 4;
      const wide = mix(0.125, 0.175, smooth(0, 0.6, t));
      const deep = mix(0.1, 0.13, smooth(0, 0.7, t));
      const at: Vec3 = [wide * Math.cos(theta), mix(waist, crotch, t), deep * Math.sin(theta) - 0.01];
      settle(at, lift, 0.4 * (1 - t));
      return tailor.point(at, lift, ['spine', 'pelvis', 'thighL', 'thighR']);
    });
  });
  hold(tailor, seat.slice(0, 3), 1);
  tailor.panel({
    rows: seat,
    closed: true,
    ease: 1.05,
    part: (r) => (r < 4 ? PART.band : PART.second),
  });

  // Theta runs from the back over the wearer's left to the front, so each leg has half the ring
  const last = seat.at(-1)!;
  const half = SEAT / 2;
  const [left, right] = [last.slice(0, half), last.slice(half)];
  const under = range(CROTCH, (i) => {
    const turn = ((i + 0.5) / CROTCH) * Math.PI;
    const at: Vec3 = [0, crotch - 0.035 * Math.sin(turn), 0.115 * Math.cos(turn) - 0.01];
    return tailor.point(at, lift, ['pelvis', 'thighL', 'thighR']);
  });
  tailor.gusset(left.at(-1)!, right[0]!, under[0]!);
  tailor.gusset(right.at(-1)!, left[0]!, under.at(-1)!);

  const DOWN = 56;
  const legs = ([1, -1] as const).map((side) => {
    const ring = side > 0 ? [...left, ...under] : [...right, ...under.slice().reverse()];
    const from = ring.map((i) => {
      const at = tailor.worn[i]!;
      return Math.atan2(at[2], at[0] - side * 0.09);
    });
    const rows = [
      ring,
      ...range(DOWN, (k) => {
        const t = (k + 1) / DOWN;
        const y = mix(crotch - 0.02, 0.115, t);
        const start = side > 0 ? -TAU / 4 : TAU / 4;
        return ring.map((_, c) => {
          const regular = start + (TAU * (c + 0.5)) / ring.length;
          const own = from[c]! + Math.round((regular - from[c]!) / TAU) * TAU;
          const angle = mix(own, regular, smooth(0, 0.3, t));
          const radius = t > 0.94 ? 0.045 : mix(0.09, 0.066, t);
          const at: Vec3 = [
            side * mix(0.094, 0.1, t) + radius * Math.cos(angle),
            y,
            radius * 1.1 * Math.sin(angle) + mix(-0.004, -0.018, t),
          ];
          settle(at, lift, 0);
          at[0] = side * Math.max(0.004, side * at[0]);
          return tailor.point(at, lift, side > 0 ? LEGS.L : LEGS.R);
        });
      }),
    ];
    hold(tailor, rows.slice(-3), 0.6);
    tailor.panel({
      rows,
      closed: true,
      tube: true,
      girth: (r) => (r > DOWN - 6 ? 0.27 : mix(0.6, 0.42, r / DOWN)),
      drop: () => 0.0131,
      part: (r) => (r >= DOWN - 6 ? PART.band : PART.second),
    });
    return rows;
  });
  return [seat, ...legs];
}

/** Rows up a hood, from the neck to the seam over its crown. */
const CROWN = 30;

/** Sews a hood that stands up round a head, on to the ring `neck` that starts at its front. */
function hood(tailor: Tailor, neck: readonly number[]) {
  const n = neck.length;
  const lift = 0.02;
  const rows = [neck.slice()];
  for (let r = 1; r <= CROWN; r++) {
    const t = r / CROWN;
    const arch = Math.min(1, Math.max(0, (t - 0.5) / 0.5));
    const wide = mix(0.1, 0.128, smooth(0, 0.35, t)) * Math.sqrt(1 - arch * arch);
    const row = range(r === CROWN ? n / 2 : n, (c) => {
      // From 1 at the front edges to 0 down the middle of the back
      const side = c < n / 2 ? -1 : 1;
      const q = Math.abs((c + 0.5) / n - 0.5) * 2;
      const angle = q * mix(Math.PI, 0.66 * Math.PI, smooth(0, 0.35, t));
      const z = -0.01 - 0.135 * Math.cos(angle) * mix(1, 0.9, arch);
      const top = 1.8 - 0.05 * (1 - q) ** 2;
      const own = tailor.worn[neck[c]!]!;
      const y = mix(1.5, top, t < 0.5 ? t * 1.12 : 0.56 + 0.44 * Math.sin((arch * Math.PI) / 2));
      const at: Vec3 = [side * wide * Math.sin(angle), y, z];
      vec3.lerp(at, own, at, smooth(0, 0.22, t));
      settle(at, lift, 0);
      return tailor.point(at, lift, ['chest', 'head']);
    });
    // Its halves are sewn together over the crown
    rows.push(r === CROWN ? [...row, ...row.slice().reverse()] : row);
  }
  rows.reverse();
  hold(tailor, [rows.flatMap((row) => [row[0]!, row.at(-1)!]), ...rows.slice(0, 3)], 0.4);
  tailor.panel({ rows, closed: false, ease: 1.04 });
  return rows;
}

/** A hoodie with its hood up over nobody's head, and the joggers that go with it. */
function hoodie(): Pattern {
  const tailor = createTailor();
  const trousers = joggers(tailor);
  tailor.layer();
  const cut: YokeCut = {
    lift: 0.02,
    neck: { wide: 0.088, deep: 0.082, y: 1.5, dip: 0.055 },
    arm: 0.088,
    rows: 17,
    y: 1.27,
    ease: 1.06,
  };
  const top = yoke(tailor, cut);
  tailor.panel({ rows: top.points, closed: true, ease: cut.ease });
  hold(tailor, top.points.slice(0, 2), 0.8);
  const ring = top.points[0]!;
  const middle = FRONT / 2;
  const over = hood(tailor, [...ring.slice(middle), ...ring.slice(0, middle)]);

  const { body, sleeves } = part(tailor, top.points.at(-1)!, cut);
  const ROWS = 36;
  const trunk = [
    body,
    ...range(ROWS, (k) => {
      const t = (k + 1) / ROWS;
      return body.map((_, c) => {
        const theta = (32 + (c * 360) / body.length + 1.5) * DEGREES;
        const slim = t > 0.86 ? 0.9 : 1;
        const at: Vec3 = [
          0.19 * slim * Math.cos(theta),
          mix(cut.y, 0.89, t),
          0.155 * slim * Math.sin(theta) - 0.005,
        ];
        settle(at, cut.lift, 0);
        return tailor.point(at, cut.lift, TORSO);
      });
    }),
  ];
  tailor.panel({
    rows: trunk,
    closed: true,
    girth: (r) => (r > ROWS - 6 ? 1.02 : 1.2),
    drop: () => 0.0113,
    part: (r) => (r >= ROWS - 6 ? PART.rib : PART.main),
  });
  hold(tailor, trunk.slice(-5), 0.12);
  const arms = sleeves.map(({ side, ring: hole }) =>
    sleeve(tailor, side, hole, {
      length: 0.455,
      rows: 38,
      lift: 0.014,
      ease: 1.12,
      cuff: 6,
      girth: (t) => (t > 0.84 ? 0.22 : mix(0.5, 0.44, t)),
      worn: (t) => (t > 0.84 ? 0.042 : mix(0.082, 0.066, t)),
    }),
  );
  warps(tailor, [over, top.points, trunk, ...arms, ...trousers]);
  return tailor.finish();
}

/** A long coat worn open over nothing, so its lining shows, with a turned-down collar. */
function coat(): Pattern {
  const tailor = createTailor();
  const cut: YokeCut = {
    lift: 0.014,
    neck: { wide: 0.092, deep: 0.085, y: 1.505, dip: 0.09 },
    arm: 0.082,
    rows: 17,
    y: 1.29,
    ease: 1.04,
    open: true,
  };
  const top = yoke(tailor, cut);
  tailor.panel({ rows: top.points, closed: false, ease: cut.ease });
  hold(tailor, top.points.slice(0, 3), 0.8);

  // The collar stands up from the neck and folds down over the shoulders
  const neck = top.points[0]!;
  const [STAND, FALL] = [3, 8];
  const collar = [
    ...range(STAND + FALL, (k) => {
      const down = FALL - k;
      const fold = Math.max(0, down) * 0.0095;
      const up = down > 0 ? 0.03 : 0.03 + down * 0.01;
      return neck.map((i, c) => {
        const at = tailor.worn[i]!;
        const away = Math.hypot(at[0], at[2] + 0.015) || 1;
        const q = Math.abs((c + 0.5) / neck.length - 0.5) * 2;
        const long = fold * (1 + 0.5 * smooth(0.75, 1, q));
        const flare = 1 + (long * 0.8 + (down > 0 ? 0.013 : 0.004)) / away;
        const y = at[1] + up - long * 0.75;
        const place: Vec3 = [at[0] * flare, y, (at[2] + 0.015) * flare - 0.015];
        settle(place, down > 0 ? 0.028 : cut.lift, 0);
        return tailor.point(place, down > 0 ? 0.026 : cut.lift, ['chest']);
      });
    }),
    neck,
  ];
  hold(tailor, collar.slice(0, -1), 0.35);
  tailor.panel({ rows: collar, closed: false, part: PART.collar });

  const { body, sleeves } = part(tailor, top.points.at(-1)!, cut);
  const ROWS = 72;
  const LONG = 0.86;
  const trunk = [
    body,
    ...range(ROWS, (k) => {
      const t = (k + 1) / ROWS;
      return body.map((_, c) => {
        const gape = 4 + 10 * t;
        const theta = (90 + gape + ((c + 0.5) * (360 - gape * 2)) / body.length) * DEGREES;
        const at: Vec3 = [
          mix(0.185, 0.25, t) * Math.cos(theta),
          cut.y - LONG * t,
          mix(0.145, 0.22, t) * Math.sin(theta),
        ];
        settle(at, cut.lift, 0);
        return tailor.point(at, cut.lift, ['chest', 'spine', 'pelvis', 'thighL', 'thighR']);
      });
    }),
  ];
  tailor.panel({
    rows: trunk,
    closed: false,
    girth: (r) => mix(1.08, 1.42, r / ROWS),
    drop: () => LONG / ROWS,
  });
  const arms = sleeves.map(({ side, ring }) =>
    sleeve(tailor, side, ring, {
      length: 0.47,
      rows: 38,
      lift: cut.lift,
      ease: 1.02,
      cuff: 5,
      cuffPart: PART.trim,
      girth: (t) => mix(0.5, 0.36, t),
      worn: (t) => mix(0.08, 0.058, t),
    }),
  );
  warps(tailor, [collar, top.points, trunk, ...arms]);
  return tailor.finish();
}

export const GARMENTS = { dress, hoodie, coat } as const;
export type GarmentName = keyof typeof GARMENTS;
