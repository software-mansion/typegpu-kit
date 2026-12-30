// The shapes of the small things in the week, sculpted once

import type { TgpuRoot } from 'typegpu';
import { ball, blend, limb, sculpt, type Field, type Part } from './sculpt.ts';

/** What a vertex of a person belongs to, in its `uv.x`. */
export const PART = {
  shirt: 0,
  skin: 1,
  hair: 2,
  left: 3,
  right: 4,
  trousers: 5,
  dark: 6,
} as const;
/** A person's shoulders: how high, and how far out. */
export const SHOULDER = { y: 0.235, x: 0.058 } as const;

const box = (x: number, y: number, z: number) => [x, y, z] as const;

const arm = (side: -1 | 1): Part => {
  const [x, y] = [SHOULDER.x * side, SHOULDER.y];
  return {
    field: limb([x, y, 0], [x + 0.028 * side, y - 0.1, 0.012], 0.021, 0.017),
    low: box(x - 0.06, y - 0.14, -0.04),
    high: box(x + 0.06, y + 0.04, 0.05),
    cell: 0.011,
    id: side < 0 ? PART.left : PART.right,
  };
};

export const personMesh = (root: TgpuRoot) =>
  sculpt(root, [
    {
      field: blend(
        0.03,
        limb([0, 0.14, 0], [0, 0.225, 0], 0.056, 0.05),
        limb([-0.03, 0.235, 0], [0.03, 0.235, 0], 0.036),
      ),
      low: box(-0.09, 0.06, -0.08),
      high: box(0.09, 0.3, 0.08),
      cell: 0.013,
      id: PART.shirt,
    },
    {
      field: blend(
        0.02,
        limb([-0.027, 0.03, 0], [-0.027, 0.12, 0], 0.024, 0.03),
        limb([0.027, 0.03, 0], [0.027, 0.12, 0], 0.024, 0.03),
      ),
      low: box(-0.08, -0.01, -0.05),
      high: box(0.08, 0.17, 0.05),
      cell: 0.011,
      id: PART.trousers,
    },
    {
      field: ball(0, 0.335, 0, 0.066),
      low: box(-0.09, 0.25, -0.09),
      high: box(0.09, 0.42, 0.09),
      cell: 0.013,
      id: PART.skin,
    },
    {
      // A cap of hair over the back of the head
      field: (x, y, z) =>
        Math.max(Math.hypot(x, y - 0.34, z + 0.006) - 0.074, (0.35 - y) * 0.8 + (z - 0.004) * 0.75),
      low: box(-0.1, 0.25, -0.1),
      high: box(0.1, 0.44, 0.1),
      cell: 0.011,
      id: PART.hair,
    },
    ...([-1, 1] as const).map((side): Part => ({
      field: ball(0.024 * side, 0.338, 0.062, 0.0095),
      low: box(0.024 * side - 0.018, 0.32, 0.045),
      high: box(0.024 * side + 0.018, 0.356, 0.08),
      cell: 0.005,
      id: PART.dark,
    })),
    arm(-1),
    arm(1),
  ]);

/** An umbrella held at the origin: `uv.x` is 1 on its pole. */
export const brollyMesh = (root: TgpuRoot) => {
  const RADIUS = 0.2;
  const dome: Field = (x, y, z) => {
    const across = Math.hypot(x, z);
    const angle = Math.atan2(z, x);
    // Eight ribs, with the cloth scalloped between them
    const scallop = 0.014 * Math.abs(Math.sin(angle * 4));
    const outside = Math.hypot(across, (y - 0.4) * 1.25) - RADIUS;
    const inside = Math.hypot(across, (y - 0.38) * 1.35) - RADIUS * 0.86;
    return Math.max(outside, -inside, 0.425 + scallop - y);
  };
  return sculpt(root, [
    { field: dome, low: box(-0.24, 0.38, -0.24), high: box(0.24, 0.6, 0.24), cell: 0.0115 },
    {
      field: limb([0, 0.2, 0], [0, 0.585, 0], 0.0085),
      low: box(-0.03, 0.17, -0.03),
      high: box(0.03, 0.62, 0.03),
      cell: 0.0075,
      id: 1,
    },
  ]);
};

/** A swimming ring round the origin. */
export const ringMesh = (root: TgpuRoot) =>
  sculpt(root, [
    {
      field: (x, y, z) => Math.hypot(Math.hypot(x, z) - 0.135, y) - 0.052,
      low: box(-0.21, -0.07, -0.21),
      high: box(0.21, 0.07, 0.21),
      cell: 0.016,
    },
  ]);

/** What makes a duck of a block: head, beak, eyes and tail, looking along +x. */
export const duckMesh = (root: TgpuRoot) =>
  sculpt(root, [
    {
      field: blend(0.1, ball(0.2, 0.24, 0, 0.215), ball(0.16, 0.02, 0, 0.17)),
      low: box(-0.1, -0.05, -0.26),
      high: box(0.46, 0.49, 0.26),
      cell: 0.022,
    },
    {
      field: blend(
        0.02,
        (x, y, z) => (Math.hypot((x - 0.4) / 1.5, (y - 0.2) / 0.55, z / 1.15) - 0.085) * 0.55,
        (x, y, z) => (Math.hypot((x - 0.38) / 1.2, (y - 0.165) / 0.4, z) - 0.08) * 0.4,
      ),
      low: box(0.24, 0.1, -0.13),
      high: box(0.56, 0.28, 0.13),
      cell: 0.014,
      id: 1,
    },
    ...([-1, 1] as const).map((side): Part => ({
      field: ball(0.33, 0.31, 0.135 * side, 0.034),
      low: box(0.28, 0.26, 0.135 * side - 0.05),
      high: box(0.38, 0.36, 0.135 * side + 0.05),
      cell: 0.011,
      id: 2,
    })),
    {
      field: limb([-0.33, 0.0, 0], [-0.47, 0.15, 0], 0.09, 0.02),
      low: box(-0.52, -0.1, -0.12),
      high: box(-0.2, 0.2, 0.12),
      cell: 0.02,
    },
  ]);

/** The cloud, about 1.7 wide: billows over a flatter base. */
export const cloudMesh = (root: TgpuRoot) => {
  const billows = blend(
    0.16,
    ball(0, 0.12, 0, 0.42),
    ball(-0.42, 0, 0.05, 0.3),
    ball(0.44, 0.02, 0.02, 0.32),
    ball(0.2, 0.27, -0.06, 0.3),
    ball(-0.2, 0.22, 0.1, 0.27),
    ball(0.12, -0.02, 0.26, 0.28),
    ball(-0.18, -0.02, -0.24, 0.28),
    ball(0.72, -0.07, 0, 0.17),
    ball(-0.7, -0.08, 0.02, 0.16),
    ball(-0.42, 0.02, 0.24, 0.18),
    ball(0.45, 0.0, 0.25, 0.19),
  );
  return sculpt(root, [
    {
      field: (x, y, z) => {
        const cut = -0.2 - y;
        const body = billows(x, y, z);
        const h = Math.max(0.14 - Math.abs(body - cut), 0) / 0.14;
        return Math.max(body, cut) + h * h * 0.14 * 0.25;
      },
      low: box(-1, -0.32, -0.66),
      high: box(1, 0.72, 0.66),
      cell: 0.045,
    },
  ]);
};
