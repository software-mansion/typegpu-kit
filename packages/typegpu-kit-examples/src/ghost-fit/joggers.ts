// Joggers: a waistband, a seat that parts at the crotch, and two legs gathered at the ankle

import type { Vec3 } from 'math';
import type { BoneName } from './body.ts';
import { backwards, clear, hold, mix, range, settle, smooth, TAU } from './cut.ts';
import { PART, type Tailor } from './pattern.ts';

/** Columns round the trousers' waist, and across the crotch from front to back. */
const [SEAT, CROTCH] = [104, 12];
const LEGS = {
  L: ['pelvis', 'thighL', 'shinL'],
  R: ['pelvis', 'thighR', 'shinR'],
} as const satisfies Record<string, readonly BoneName[]>;

/** Sews joggers, and returns their panels. */
export function joggers(tailor: Tailor) {
  const lift = 0.011;
  const [waist, crotch] = [1.05, 0.8];
  const ROWS = 20;
  const seat = range(ROWS + 1, (r) => {
    const t = r / ROWS;
    return range(SEAT, (c) => {
      const theta = ((c + 0.5) / SEAT) * TAU - TAU / 4;
      const wide = mix(0.125, 0.175, smooth(0, 0.6, t));
      const deep = mix(0.1, 0.13, smooth(0, 0.7, t));
      const at: Vec3 = [
        wide * Math.cos(theta),
        mix(waist, crotch, t),
        deep * Math.sin(theta) - 0.01,
      ];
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
  tailor.gusset(left.at(-1)!, right[0]!, under[0]!, PART.second);
  tailor.gusset(right.at(-1)!, left[0]!, under.at(-1)!, PART.second);

  const DOWN = 56;
  const legs = ([1, -1] as const).map((side) => {
    const ring = side > 0 ? [...left, ...under] : [...right, ...backwards(under)];
    const from = ring.map((i) => {
      const at = tailor.worn[i]!;
      return Math.atan2(at[2], at[0] - side * 0.09);
    });
    const rows = [
      ring,
      ...range(DOWN, (k) => {
        const t = (k + 1) / DOWN;
        const y = mix(crotch - 0.02, 0.08, t);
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
    clear(tailor, rows);
    tailor.panel({
      rows,
      closed: true,
      tube: true,
      girth: (r) => (r > DOWN - 6 ? 0.27 : mix(0.58, 0.35, r / DOWN)),
      drop: () => 0.0124,
      part: (r) => (r >= DOWN - 6 ? PART.band : PART.second),
    });
    return rows;
  });
  return [seat, ...legs];
}
