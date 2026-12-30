// The cat that sleeps on a washing line, and the pigeon that sits on your unread mail

import type { meshPool } from '@typegpu/kit';
import { egg, limb, melt, sculpt } from './sculpt.ts';
import { hexToLinearRgb } from './colours.ts';
import { FINISH } from './stone.ts';
import type { Street } from './street.ts';

type Rgb = readonly [number, number, number];
const rgb = (hex: string): Rgb => {
  const { x, y, z } = hexToLinearRgb(hex);
  return [x, y, z];
};
const mixed = (a: Rgb, b: Rgb, t: number): Rgb => {
  const s = Math.min(Math.max(t, 0), 1);
  return [a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * s, a[2] + (b[2] - a[2]) * s];
};

const GINGER = rgb('#e8832f');
const STRIPE = rgb('#a94a16');
const MILK = rgb('#fff1df');
const NOSE = rgb('#d9606a');
const INK = rgb('#2b1a16');

const HEAD = [0.39, 0.035, 0.07] as const;
/** The far legs, limp, then the near ones, folded along the line. */
const LEGS = [
  {
    elbow: [0.24, -0.08, -0.105],
    paw: [0.2, -0.2, -0.1],
    knee: [-0.24, -0.06, -0.13],
    foot: [-0.16, -0.19, -0.12],
  },
  {
    elbow: [0.13, -0.035, 0.13],
    paw: [0.27, -0.055, 0.15],
    knee: [-0.12, 0.0, 0.15],
    foot: [-0.05, -0.055, 0.155],
  },
] as const;

/** Lies along its line on its belly, the near legs tucked up on it, the far ones dangling. */
function catField(x: number, y: number, z: number): number {
  let body = egg(x, y, z, [0, 0.075, 0], [0.3, 0.115, 0.125]);
  body = melt(body, egg(x, y, z, [-0.23, 0.075, 0], [0.14, 0.13, 0.135]), 0.08);
  body = melt(body, egg(x, y, z, [0.22, 0.07, 0], [0.13, 0.11, 0.115]), 0.08);
  for (const [i, side] of [-1, 1].entries()) {
    const [fx, hind] = [0.2 - i * 0.03, -0.2 - i * 0.02];
    const { elbow, paw, knee, foot } = LEGS[i]!;
    const legs = Math.min(
      melt(
        limb(x, y, z, [fx, 0.04, side * 0.075], elbow, 0.05, 0.04),
        limb(x, y, z, elbow, paw, 0.038, 0.03),
        0.02,
      ),
      melt(
        limb(x, y, z, [hind, 0.04, side * 0.09], knee, 0.07, 0.045),
        limb(x, y, z, knee, foot, 0.04, 0.03),
        0.02,
      ),
    );
    const paws = Math.min(
      egg(x, y, z, [paw[0] + 0.006, paw[1] - 0.022, paw[2] + 0.01], [0.04, 0.036, 0.046]),
      egg(x, y, z, [foot[0] + 0.006, foot[1] - 0.022, foot[2] + 0.01], [0.041, 0.036, 0.048]),
    );
    body = melt(body, melt(legs, paws, 0.03), 0.05);
  }
  const [hx, hy, hz] = HEAD;
  let head = egg(x, y, z, HEAD, [0.118, 0.098, 0.1]);
  const cheeks = Math.min(
    egg(x, y, z, [hx - 0.035, hy - 0.035, hz + 0.075], [0.042, 0.032, 0.035]),
    egg(x, y, z, [hx + 0.035, hy - 0.035, hz + 0.075], [0.042, 0.032, 0.035]),
  );
  head = melt(head, cheeks, 0.03);
  for (const side of [-1, 1]) {
    const ear = limb(
      x,
      y,
      z,
      [hx + side * 0.066, hy + 0.065, hz],
      [hx + side * 0.094, hy + 0.145, hz + 0.01],
      0.04,
      0.007,
    );
    head = melt(head, Math.max(ear, -(z - hz + 0.03), z - hz - 0.03), 0.02);
  }
  return melt(body, head, 0.045);
}

function catPaint(x: number, y: number, z: number): Rgb {
  const [hx, hy, hz] = HEAD;
  const [u, v] = [x - hx, y - hy];
  const face = z > hz + 0.045 && Math.hypot(u, v) < 0.115;
  const bands = Math.sin(x * 62 + Math.sin(y * 17) * 1.2) * 0.5 + 0.5;
  let coat = mixed(GINGER, STRIPE, (bands - 0.55) * 3.2 * (y > 0.02 ? 1 : 0.35));
  if (face) coat = mixed(GINGER, STRIPE, v > 0.045 ? (Math.cos(u * 170) - 0.2) * 2 : 0);
  const pale = Math.max(
    (-0.155 - y) * 60,
    ...[LEGS[1].paw, LEGS[1].foot].map(
      ([px, py, pz]) => (0.066 - Math.hypot(x - px - 0.015, y - py + 0.02, z - pz)) * 80,
    ),
    (0.052 - Math.hypot(u, (v + 0.045) * 1.2)) * (z > hz + 0.03 ? 90 : 0),
    (0.035 - y) * (x > 0.1 && x < 0.34 && Math.abs(z) < 0.07 ? 30 : 0),
  );
  coat = mixed(coat, MILK, pale);
  if (!face) return coat;
  if (Math.hypot(u, (v + 0.018) * 1.4) < 0.0135) return NOSE;
  // Closed eyes, two content little arcs
  for (const side of [-1, 1]) {
    const [ex, ey] = [u - side * 0.048, v - 0.022];
    if (Math.abs(ex) < 0.027 && Math.abs(ey + Math.sqrt(0.0011 - ex * ex) - 0.024) < 0.0062) {
      return INK;
    }
  }
  return coat;
}

function tailField(x: number, y: number, z: number): number {
  let tail = 9;
  let from: readonly [number, number, number] = [0, 0, 0];
  for (let i = 1; i <= 9; i++) {
    const t = i / 9;
    const to = [
      -0.09 * Math.sin(t * 2.2) - 0.02,
      -0.42 * t * t - 0.04 * t,
      0.05 * Math.sin(t * 5),
    ] as const;
    tail = melt(tail, limb(x, y, z, from, to, 0.036 - t * 0.008), 0.01);
    from = to;
  }
  return tail;
}

const SLATE = rgb('#7f8ca3');
const PALE = rgb('#b9c3d1');
const COAL = rgb('#2f3542');
const SHEEN = rgb('#2f8f7a');
const PURPLE = rgb('#7d4f97');
const BEAK = rgb('#3b3a3f');
const FEET = rgb('#e0574a');

function pigeonField(x: number, y: number, z: number): number {
  // Leans back a little, so its chest leads
  const [a, b] = [x * 0.94 + (y - 0.12) * 0.34, (y - 0.12) * 0.94 - x * 0.34];
  let body = egg(a, b, z, [0, 0, 0], [0.155, 0.092, 0.085]);
  body = melt(body, limb(x, y, z, [0.1, 0.17, 0], [0.128, 0.245, 0], 0.052, 0.036), 0.06);
  body = melt(body, egg(x, y, z, [0.135, 0.262, 0], [0.047, 0.042, 0.038]), 0.02);
  body = Math.min(body, limb(x, y, z, [0.17, 0.258, 0], [0.208, 0.246, 0], 0.013, 0.004));
  body = melt(body, egg(a, b, z, [-0.19, 0.0, 0], [0.11, 0.018, 0.05]), 0.04);
  for (const side of [-1, 1]) {
    body = Math.min(
      body,
      limb(x, y, z, [0.02, 0.05, side * 0.035], [0.025, 0.004, side * 0.035], 0.008),
    );
    // Folded wings, a little proud of the body
    body = melt(body, egg(a, b, z, [-0.05, 0.012, side * 0.07], [0.15, 0.06, 0.024]), 0.012);
  }
  return body;
}

function pigeonPaint(x: number, y: number, z: number): Rgb {
  const [a, b] = [x * 0.94 + (y - 0.12) * 0.34, (y - 0.12) * 0.94 - x * 0.34];
  if (y < 0.045 && Math.abs(Math.abs(z) - 0.035) < 0.012 && Math.abs(x - 0.02) < 0.014) return FEET;
  if (Math.hypot(x - 0.15, y - 0.272) < 0.009 && Math.abs(z) > 0.02) return rgb('#ff8a2a');
  if (x > 0.176) return BEAK;
  if (y > 0.235) return SLATE;
  if (y > 0.17) return mixed(SHEEN, PURPLE, (y - 0.18) * 22 + Math.sin(z * 60) * 0.4);
  if (a < -0.22) return COAL;
  const wing = Math.abs(z) > 0.05 && a < 0.07;
  if (wing && (Math.abs(a + 0.09) < 0.014 || Math.abs(a + 0.14) < 0.013) && b < 0.03) return COAL;
  return wing ? PALE : SLATE;
}

function wingField(x: number, y: number, z: number): number {
  // Reaches out along z from the shoulder
  const flat = egg(x, y, z, [-0.02, 0, 0.13], [0.095, 0.014, 0.16]);
  return melt(flat, egg(x, y, z, [-0.05, 0, 0.27], [0.055, 0.009, 0.11]), 0.04);
}

/** Where the animals are, and how they feel. */
export interface Mood {
  readonly cat: readonly [x: number, y: number, z: number];
  /** 0 asleep, 1 with one eye open. */
  readonly awake: number;
  readonly pigeon: readonly [x: number, y: number, z: number];
  /** 1 or -1, the way it faces along the line. */
  readonly facing: number;
  /** 0 perched, 1 in the air. */
  readonly flying: number;
  readonly wind: number;
}

export function createAnimals(pool: meshPool.MeshPool, street: Street) {
  const { set, ball } = street;
  const model = (data: meshPool.MeshData) => pool.add({ meshes: [data], images: [] });
  const cat = model(
    sculpt(catField, { low: [-0.42, -0.3, -0.22], high: [0.56, 0.26, 0.22] }, 0.0105, catPaint),
  );
  const tail = model(
    sculpt(tailField, { low: [-0.18, -0.54, -0.1], high: [0.06, 0.06, 0.1] }, 0.011, (_x, y) =>
      Math.sin(y * 70) > 0.2 ? STRIPE : GINGER,
    ),
  );
  const pigeon = model(
    sculpt(
      pigeonField,
      { low: [-0.34, -0.03, -0.12], high: [0.23, 0.33, 0.12] },
      0.0085,
      pigeonPaint,
    ),
  );
  const wing = model(
    sculpt(wingField, { low: [-0.14, -0.03, -0.04], high: [0.1, 0.03, 0.42] }, 0.0085, (x, _y, z) =>
      z > 0.3 || Math.abs(x + 0.06) < 0.012 ? COAL : PALE,
    ),
  );
  const hidden = { scale: [0, 0, 0] as [number, number, number] };
  const fur = { finish: FINISH.fur };
  const ids = {
    cat: set.add(cat, fur),
    tail: set.add(tail, fur),
    pigeon: set.add(pigeon, fur),
    wings: [set.add(wing, hidden), set.add(wing, hidden)] as const,
    eye: set.add(ball, { ...hidden, color: [1, 0.72, 0.12], roughness: 0.2 }),
    pupil: set.add(ball, { ...hidden, color: [0.01, 0.01, 0.01], roughness: 0.15 }),
  };

  return {
    write(time: number, mood: Mood) {
      const [x, y, z] = mood.cat;
      const breath = 1 + Math.sin(time * 1.9) * 0.022;
      set.write(ids.cat, { position: [x, y, z], scale: [1, breath + mood.awake * 0.1, breath] });
      const swing = Math.sin(time * 1.25) * 0.22 + mood.wind * Math.sin(time * 11) * 0.35;
      const lift = mood.wind * 0.9 + mood.awake * 1.3;
      set.write(ids.tail, {
        position: [x - 0.345, y + 0.085, z],
        rotation: [
          Math.sin(lift / 2) * Math.cos(swing / 2),
          -Math.sin(lift / 2) * Math.sin(swing / 2),
          Math.cos(lift / 2) * Math.sin(swing / 2),
          Math.cos(lift / 2) * Math.cos(swing / 2),
        ],
      });
      const open = mood.awake;
      const [ex, ey] = [x + HEAD[0] + 0.048, y + HEAD[1] + 0.024];
      set.write(ids.eye, {
        position: [ex, ey, z + HEAD[2] + 0.084],
        scale: open > 0.02 ? [0.056, 0.05 * open, 0.028] : [0, 0, 0],
      });
      set.write(ids.pupil, {
        position: [ex, ey, z + HEAD[2] + 0.095],
        scale: open > 0.02 ? [0.017, 0.043 * open, 0.016] : [0, 0, 0],
      });

      const [px, py, pz] = mood.pigeon;
      const { facing, flying } = mood;
      const nod = flying > 0 ? 0.5 : Math.max(Math.sin(time * 2.3), 0.7) * 0.05 - 0.03;
      const turned = facing > 0 ? 0 : Math.PI;
      const bow = Math.sin(nod / 2);
      set.write(ids.pigeon, {
        position: [px, py, pz],
        rotation: [0, Math.sin(turned / 2), bow, Math.cos(turned / 2)],
      });
      for (const [i, id] of ids.wings.entries()) {
        const side = i === 0 ? 1 : -1;
        const beat = Math.sin(time * 38) * 0.95 + 0.25;
        const show = flying > 0 ? 1 : 0;
        // Around x for the beat, then around y to the other side
        const [s, c] = [Math.sin(-beat / 2), Math.cos(beat / 2)];
        set.write(id, {
          position: [px, py + 0.15, pz + side * 0.05],
          rotation: side > 0 ? [s, 0, 0, c] : [0, c, -s, 0],
          scale: [show, show, show],
        });
      }
    },
  };
}
