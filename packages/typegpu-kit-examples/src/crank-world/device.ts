// The console and the table it lies on: lacquer, metal and paper under studio light

import { instances, shading, type meshPool, type Scope } from '@typegpu/kit';
import { d, std, tgpu } from 'typegpu';
import { isUnder, SCREEN, throughScreen } from './bits.ts';
import { times, turn, type Quat } from './rig.ts';
import {
  arc,
  ball,
  block,
  loft,
  outline,
  post,
  ring,
  turned,
  type Plate,
  type Skin,
} from './shapes.ts';

const TAU = Math.PI * 2;
const AROUND = 160;

/** The case seen from above. The origin is the middle of the screen, on the case's top face. */
export const CASE: Plate = { half: [1.5, 1.92], corner: 0.78, z: 0.46 };
const HALF = d.vec2f(...CASE.half);
const THICK = 0.62;
/** How far the case stands over the table, on a smaller foot. */
const FOOT = 0.6;
export const TABLE = -THICK - FOOT;
const BEVEL = 0.17;

/** The crank's axle, along +x out of the case's side, and the length of its arm. */
export const HUB = [CASE.half[0], -THICK / 2, 0] as const;
export const ARM = 0.7;
/** The middle of its grip along the axle, from the hub. */
export const GRIP = 0.68;
/** Teeth round the ratchet, which the crank clicks past. */
export const TEETH = 16;

/** The two buttons on the lid: where they are, and their radius. */
export const BUTTONS = [
  { x: 0.86, z: 1.52, r: 0.2 },
  { x: 0.42, z: 1.82, r: 0.15 },
] as const;
/** How high a button stands, and how far it sinks. */
export const BUTTON = { high: 0.118, travel: 0.075 };

export const COLORS = {
  vermilion: { case: [0.78, 0.04, 0.016], grip: [0.1, 0.01, 0.016], table: [0.035, 0.2, 0.25] },
  cobalt: { case: [0.012, 0.06, 0.5], grip: [0.8, 0.2, 0.015], table: [0.6, 0.2, 0.085] },
  pine: { case: [0.008, 0.15, 0.09], grip: [0.7, 0.08, 0.06], table: [0.55, 0.22, 0.18] },
  plum: { case: [0.16, 0.014, 0.13], grip: [0.85, 0.34, 0.03], table: [0.2, 0.3, 0.1] },
} as const;
export type ColorName = keyof typeof COLORS;

/** The distance from a point to the case's outline as seen from above, negative inside. */
export const toCase = (at: d.v2f) => {
  'use gpu';
  const q = std.abs(at - d.vec2f(0, CASE.z)) - HALF + CASE.corner;
  return std.length(std.max(q, d.vec2f())) + std.min(std.max(q.x, q.y), 0) - CASE.corner;
};

const Thing = instances.define('Thing', {
  host: {
    /** 1 for the table, which darkens under the case. */
    ground: d.f32,
  },
  material: (pixel, base) => {
    'use gpu';
    const at = pixel.point.position;
    if (isUnder(at)) {
      if (throughScreen(at)) std.discard();
    }
    const made = shading.Material(base);
    if (pixel.instance.ground > 0.5) {
      const away = toCase(at.xz);
      made.occlusion = 1 - 0.75 * std.exp(-std.max(away + 0.25, 0) * 2.2);
      made.color *= 0.55 + 0.45 * made.occlusion;
    }
    return made;
  },
});

/** Softboxes over a bright cyclorama. */
export const studio = tgpu.fn(
  [d.vec3f],
  d.vec3f,
)((direction) => {
  'use gpu';
  const wall = std.mix(0.5, 0.95, std.smoothstep(-0.5, 0.7, direction.y));
  let light = d.vec3f(0.98, 0.98, 1) * wall * 0.32;
  // A tall window behind, whose edge the lid and the glass mirror as a slanting glare
  const slant = std.dot(direction, std.normalize(d.vec3f(-0.62, -0.62, -0.42)));
  const across = std.dot(direction, std.normalize(d.vec3f(0.62, 0, -0.78)));
  const bars = std.smoothstep(0.012, 0.022, std.abs(slant - 0.13));
  const pane = std.smoothstep(0.0, 0.03, slant) * std.smoothstep(0.5, 0.46, slant) * bars;
  const window = pane * std.smoothstep(0.75, 0.7, std.abs(across)) * std.step(0, direction.y);
  light += d.vec3f(1, 0.96, 0.9) * window * 1.5;
  const right = std.dot(direction, std.normalize(d.vec3f(0.9, 0.35, -0.1)));
  light += d.vec3f(0.85, 0.93, 1) * std.smoothstep(0.93, 0.965, right) * 2.2;
  return light;
});

const shell = (): Skin[] => {
  const inset = (amount: number, y: number) => ring(AROUND, y, outline(CASE, amount));
  const bevel = (steps: number, y: number, from: number, to: number) =>
    arc(steps, [BEVEL, y], BEVEL, from, to).map(([r, h]) => inset(r, h));
  const seam = -THICK * 0.56;
  return [
    [
      ring(AROUND, 0, SCREEN * 1.06),
      ring(AROUND, 0, SCREEN * 1.2),
      ...bevel(8, -BEVEL, Math.PI / 2, Math.PI),
      inset(0, seam + 0.014),
    ].toReversed(),
    // The parting line, where the lid meets the tray
    [inset(0.02, seam - 0.014), inset(0.02, seam + 0.014), inset(0, seam + 0.0141)],
    [
      ring(AROUND, -THICK, 0),
      ...bevel(8, -THICK + BEVEL, Math.PI * 1.5, Math.PI),
      inset(0, seam - 0.014),
      inset(0.02, seam - 0.0141),
    ],
  ];
};

/** The ring round the screen, down into the case. */
const bezel = () =>
  turned(AROUND, [[[1.1, -0.01], ...arc(8, [1.045, -0.005], 0.055, 0, Math.PI), [0.985, -0.16]]]);

const gear = (): Skin[] => {
  const steps = TEETH * 12;
  const tooth = (inner: number, outer: number) => (angle: number) => {
    const t = ((angle / TAU) * TEETH) % 1;
    // A ratchet's saw: a slow climb and a sheer drop
    return inner + (outer - inner) * (t < 0.8 ? t / 0.8 : (1 - t) / 0.2);
  };
  return [
    [ring(steps, 0, 0), ring(steps, 0, tooth(0.235, 0.29))],
    [ring(steps, 0, tooth(0.235, 0.29)), ring(steps, 0.07, tooth(0.235, 0.29))],
    [ring(steps, 0.07, tooth(0.235, 0.29)), ring(steps, 0.07, 0)],
  ];
};

/** Adds the console and the table, and returns what the crank and the colours move. */
export function createDevice(root: Scope, pool: meshPool.MeshPool) {
  const things = instances.create(root, pool, { kind: Thing, capacity: 48 });
  const add = (skins: readonly Skin[], values: Parameters<typeof things.add>[1]) =>
    things.add(pool.add(loft(skins)), values);

  const lacquer = { roughness: 0.13, metallic: 0 };
  const body = add(shell(), lacquer);
  // Closes the case to the sun under the screen, where the eye looks straight through it
  add(
    turned(48, [
      [
        [1.12, -0.3],
        [0, -0.3],
      ],
    ]),
    { color: [0, 0, 0] },
  );
  add(bezel(), { color: [0.035, 0.03, 0.036], roughness: 0.12 });
  const table = things.add(
    pool.add(
      loft(
        turned(96, [
          [
            [90, 0],
            [12, 0],
            [5, 0],
            [0, 0],
          ],
        ]),
      ),
    ),
    {
      position: [0, TABLE, 0],
      roughness: 0.7,
      ground: 1,
    },
  );
  // The foot, a smaller block of the case's own colour
  const foot = add(block(0.1), {
    position: [0, TABLE + FOOT / 2, CASE.z - 0.1],
    scale: [CASE.half[0] - 0.62, FOOT / 2 + 0.02, CASE.half[1] - 0.72],
    roughness: 0.4,
  });

  const buttons = BUTTONS.map(({ x, z, r }) =>
    add(
      turned(48, [
        [[r, -0.05], ...arc(6, [r - 0.05, 0.06], 0.05, 0, Math.PI / 2), [0, BUTTON.high]],
      ]),
      { position: [x, 0, z], roughness: 0.18 },
    ),
  );
  // A thumb wheel lying half in the case, and a fan of holes for the speaker
  const wheel = add(
    turned(64, [
      [
        [0.34, 0],
        [0.34, 0.03],
        ...arc(5, [0.3, 0.05], 0.03, 0, Math.PI / 2),
        [0.26, 0.07],
        [0.1, 0.02],
        [0, 0.015],
      ],
    ]),
    {
      position: [-0.72, 0, 1.62],
      roughness: 0.2,
    },
  );
  const hole = pool.add(
    loft(
      turned(16, [
        [
          [1, 0],
          [0, 0],
        ],
      ]),
    ),
  );
  for (let k = 0; k < 9; k++) {
    const row = Math.floor(k / 3);
    things.add(hole, {
      position: [0.02 + row * 0.085 - 0.1, 0.002, 1.42 + (k % 3) * 0.085 + row * 0.0425],
      scale: 0.022,
      color: [0.01, 0.008, 0.01],
      roughness: 0.6,
    });
  }

  const steel = { color: [0.78, 0.77, 0.75] as const, metallic: 1, roughness: 0.24 };
  const sideways = turn(2, -Math.PI / 2);
  const collar = add(
    turned(48, [[[0.36, 0], ...arc(5, [0.33, 0.05], 0.03, 0, Math.PI / 2), [0, 0.08]]]),
    {
      position: [HUB[0] - 0.03, HUB[1], HUB[2]],
      rotation: sideways,
      roughness: 0.22,
    },
  );
  const ratchet = add(gear(), { ...steel, color: [0.83, 0.62, 0.3] });
  const axle = add(post(1, 32, 0.12), { ...steel, scale: [0.09, 0.36, 0.09] });
  const arm = add(block(0.25), { ...steel, scale: [0.045, ARM / 2 + 0.08, 0.085] });
  const pin = add(post(1, 24, 0.12), { ...steel, scale: [0.045, 0.16, 0.045] });
  const grip = add(
    turned(40, [
      [
        [0, 0],
        ...arc(5, [0.1, 0.05], 0.05, -Math.PI / 2, 0),
        [0.155, 0.12],
        [0.15, 0.28],
        [0.18, 0.44],
        ...arc(6, [0.1, 0.48], 0.08, 0, Math.PI / 2),
        [0, 0.562],
      ],
    ]),
    { roughness: 0.25 },
  );
  const nut = add(ball(24, 12), { ...steel, scale: [0.075, 0.045, 0.075] });

  const place = (id: typeof arm, x: number, y: number, z: number, q: Quat) =>
    things.write(id, { position: [HUB[0] + x, HUB[1] + y, HUB[2] + z], rotation: q });

  // The glass over the screen, which the planet comes straight through
  const panes = instances.create(root, pool, { capacity: 1 });
  panes.add(
    pool.add(
      loft(
        turned(64, [
          [
            [SCREEN * 0.99, 0],
            [0, 0.03],
          ],
        ]),
      ),
    ),
    {
      position: [0, -0.04, 0],
      color: [0, 0, 0],
      roughness: 0.03,
      opacity: 0.02,
    },
  );

  return {
    things,
    panes,

    /** Turns the crank to `angle` radians, forwards over the top towards the front. */
    crank(angle: number) {
      const swing = turn(0, angle);
      const out = times(swing, sideways);
      const y = Math.cos(angle);
      const z = Math.sin(angle);
      place(ratchet, 0.05, 0, 0, out);
      place(axle, 0, 0, 0, out);
      place(arm, 0.32, (y * ARM) / 2, (z * ARM) / 2, swing);
      place(pin, 0.3, y * ARM, z * ARM, out);
      // The grip turns loose on its pin, so it stays level in the hand
      place(grip, 0.4, y * ARM, z * ARM, sideways);
      place(nut, 0.37, 0, 0, out);
    },

    /** Sinks each button by a share of its travel. */
    press(shares: readonly number[]) {
      buttons.forEach((id, k) => {
        const { x, z } = BUTTONS[k]!;
        things.write(id, { position: [x, -BUTTON.travel * shares[k]!, z] });
      });
    },

    paint(name: ColorName) {
      const { case: shellColor, grip: dark, table: paper } = COLORS[name];
      things.write(body, { color: shellColor });
      things.write(foot, { color: shellColor });
      things.write(collar, { color: shellColor });
      things.write(table, { color: paper });
      for (const id of [...buttons, wheel, grip]) things.write(id, { color: dark });
    },
  };
}
