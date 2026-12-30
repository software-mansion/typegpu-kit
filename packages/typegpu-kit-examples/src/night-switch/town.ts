// The town at the switch's feet: an avenue of crooked houses, pollarded trees, lamps, neighbours
// and a cyclist, with clouds, birds and stars over it

import { KIND, MOVE, type Builder, type V2, type V3 } from './builder.ts';
import { AVENUE, heightAt } from './land.ts';

/** A small light that comes on at night: its place and reach, and when it does, 0 to 1. */
export interface Glow {
  readonly at: V3;
  readonly reach: number;
  readonly seed: number;
  readonly power: number;
}

/** The `index`th number of an even, scattered sequence from 0 to 1 (Halton). */
const scatter = (index: number, base: number) => {
  let value = 0;
  let share = 1;
  for (let i = index; i > 0; i = Math.floor(i / base)) {
    share /= base;
    value += share * (i % base);
  }
  return value;
};

interface House {
  readonly at: V2;
  /** Width, wall height and length. */
  readonly size: V3;
  /** Height of the roof's ridge over the walls. */
  readonly roof: number;
  readonly yaw?: number;
  readonly tone?: number;
  readonly roofTone?: number;
}

/** The houses along the avenue and behind it, then those up the slopes, as x, z and height. */
const PLOTS: readonly (readonly [number, number, number])[] = [
  [-4.4, 10, 1.5],
  [4.4, 10.8, 2],
  [-4.7, 13.4, 2.1],
  [4.8, 14.2, 1.4],
  [-7.7, 11.6, 2],
  [7.9, 10.4, 1.45],
  [8.2, 13.8, 2],
  [-10.6, 9.4, 1.4],
  [-10.8, 13.4, 1.5],
  [11.4, 11.6, 2.05],
  [-14, 11.4, 2],
  [14.6, 8.4, 1.5],
  [15.2, 12.6, 1.5],
  [-17.4, 8, 1.5],
  [18.6, 5.6, 2],
  [-17.2, 2.6, 2],
  [-21.6, 5.2, 1.5],
  [18.6, 0, 1.5],
  [23.4, 2.4, 1.5],
  [-20.8, -2.6, 1.6],
  [22.6, -5, 1.9],
  [-26.4, 0.6, 1.9],
  [-5, 17, 1.5],
  [5.1, 17.4, 2],
  // Out of sight on a wide picture, and down the avenue on an upright one
  [-9.2, 17.2, 2],
  [9.4, 18, 1.5],
  [-4.8, 20.8, 2],
  [4.9, 21.2, 1.5],
  [-9, 22, 1.5],
  [8.8, 23, 2.1],
  [-4.9, 25, 1.5],
  [4.8, 25.6, 2],
  [-9.4, 26.6, 2],
  [-4.7, 29.4, 2.1],
  [5, 30, 1.5],
  [9.6, 28, 1.6],
];
const HOUSES: readonly House[] = PLOTS.map(([x, z, height], i) => ({
  at: [x, z],
  size: [1.45 + scatter(i + 1, 3) * 0.5, height, 1.65 + scatter(i + 1, 5) * 0.35],
  roof: 1 + scatter(i + 1, 2) * 0.55,
  // Turned a little to the avenue, and never quite in line
  yaw: -x * 0.026 + (scatter(i + 1, 7) - 0.5) * 0.22,
  roofTone: 0.14 + scatter(i + 2, 3) * 0.4,
}));

function house(build: Builder, spec: House, index: number, glows: Glow[]) {
  const { use, box, quad, triangle, placed } = build;
  const { size, yaw = 0, roof } = spec;
  const [w, h, l] = size;
  const [x, z] = spec.at;
  const seed = scatter(index + 1, 2);
  const lean = (scatter(index + 1, 3) - 0.5) * 0.2;
  const at: V3 = [x, heightAt(x, z), z];
  const p = placed(at, yaw);
  use({ kind: KIND.wall, tone: spec.tone ?? 0.92, pivot: [x, z], seed, lift: 0.5, move: MOVE.hop });
  box(p(0, -1.2, 0), [w, h + 1.2, l], { yaw, taper: 1.06, lean });

  // The gables, then the roof with its eaves, and a crooked ridge
  const X = (w / 2) * 1.06;
  const Z = (l / 2) * 1.06;
  const ridge = lean * 1.6;
  triangle(p(-X + lean, h, Z), p(X + lean, h, Z), p(ridge, h + roof, Z));
  triangle(p(X + lean, h, -Z), p(-X + lean, h, -Z), p(ridge, h + roof, -Z));
  use({ kind: KIND.roof, tone: spec.roofTone ?? 0.5 });
  const eave = 0.2;
  const over = 0.2;
  const drop = (roof * eave) / X;
  const thick = 0.13;
  const a = [-X - eave + lean, h - drop] as const;
  const b = [X + eave + lean, h - drop] as const;
  const top = [ridge, h + roof] as const;
  const [f, g] = [Z + over, -Z - over];
  quad([
    p(b[0], b[1] + thick, f),
    p(b[0], b[1] + thick, g),
    p(top[0], top[1] + thick, g),
    p(top[0], top[1] + thick, f),
  ]);
  quad([
    p(a[0], a[1] + thick, g),
    p(a[0], a[1] + thick, f),
    p(top[0], top[1] + thick, f),
    p(top[0], top[1] + thick, g),
  ]);
  // Barge boards along the gable, ink by day and paper by night, so the roofline reads against walls and sky
  use({ kind: KIND.trim });
  for (const [side, end] of [
    [f, 1],
    [g, -1],
  ] as const) {
    for (const low of [a, b]) {
      const corners = [
        p(low[0], low[1] - 0.02, side),
        p(top[0], top[1] - 0.02, side),
        p(top[0], top[1] + thick, side),
        p(low[0], low[1] + thick, side),
      ] as const;
      const front = (low === a) === end > 0;
      quad(front ? corners : [corners[1], corners[0], corners[3], corners[2]], {
        outlined: false,
      });
    }
  }

  // An oversized chimney on the slope away from the avenue
  const out = x < 0 ? -1 : 1;
  use({ kind: KIND.wall, tone: 0.86 });
  const cx = ridge + out * w * 0.27;
  const cy = h + roof * 0.35;
  box(p(cx, cy, -l * 0.18), [0.36, roof * 0.65 + 0.5, 0.36], { yaw });
  box(p(cx, cy + roof * 0.65 + 0.5, -l * 0.18), [0.48, 0.13, 0.48], { yaw });

  // Windows and a door on the front, windows on the sides
  const pane = (wx: number, wy: number, ww: number, wh: number, number: number) => {
    use({ kind: KIND.window, tone: 0, seed: (seed * 0.62 + number * 0.137) % 1 });
    const front = Z * 0.985 + 0.05;
    const skew = lean * (wy / h);
    quad([
      p(wx - ww / 2 + skew, wy, front),
      p(wx + ww / 2 + skew, wy, front),
      p(wx + ww / 2 + skew, wy + wh, front),
      p(wx - ww / 2 + skew, wy + wh, front),
    ]);
  };
  const storeys = h > 1.7 ? 2 : 1;
  const wide = w * 0.24;
  pane(-w * 0.24, 0.42, wide, 0.46, 0);
  if (storeys === 2) {
    pane(-w * 0.24, 1.2, wide, 0.46, 1);
    pane(w * 0.24, 1.2, wide, 0.46, 2);
  }
  pane(ridge * 0.6, h + roof * 0.16, 0.28, 0.34, 3);
  const flank = (side: number, number: number, along: number) => {
    use({ kind: KIND.window, tone: 0, seed: (seed * 0.62 + number * 0.137) % 1 });
    const X0 = (w / 2) * 1.045 * side + side * 0.04;
    const z0 = along - 0.2 * side;
    const z1 = along + 0.2 * side;
    const wy = h * 0.42;
    quad([
      p(X0 + lean * 0.4, wy, z1),
      p(X0 + lean * 0.4, wy, z0),
      p(X0 + lean * 0.7, wy + 0.46, z0),
      p(X0 + lean * 0.7, wy + 0.46, z1),
    ]);
  };
  for (const side of [-1, 1]) {
    flank(side, 4, -l * 0.22);
    flank(side, 5, l * 0.22);
  }
  use({ kind: KIND.wall, tone: 0.05, seed });
  const door = Z * 0.99 + 0.04;
  quad([
    p(w * 0.08, 0, door),
    p(w * 0.4, 0, door),
    p(w * 0.4, 0.86, door),
    p(w * 0.08, 0.86, door),
  ]);

  const [gx, , gz] = p(-w * 0.2, 0, Z + 0.6);
  glows.push({
    at: [gx, heightAt(gx, gz) + 0.6, gz],
    reach: 1.4,
    seed: (seed * 0.62) % 1,
    power: 0.75,
  });
}

function pollard(build: Builder, at: V2, size: number, seed: number) {
  const { use, lathe, blob } = build;
  const ground: V3 = [at[0], heightAt(...at) - 0.2, at[1]];
  const tall = 1.5 * size;
  use({ kind: KIND.solid, tone: 0.3, pivot: at, seed, lift: 0.35, move: MOVE.bend });
  lathe(
    ground,
    [
      [0.16 * size, 0],
      [0.1 * size, tall],
    ],
    7,
  );
  use({ kind: KIND.leaf, tone: 0.72 });
  blob([ground[0], ground[1] + tall * 0.85, ground[2]], 0.95 * size, 0.95, 18);
}

function poplar(build: Builder, at: V2, size: number, seed: number) {
  const { use, lathe } = build;
  const ground: V3 = [at[0], heightAt(...at) - 0.2, at[1]];
  use({ kind: KIND.leaf, tone: 0.6, pivot: at, seed, lift: 0.3, move: MOVE.bend });
  lathe(
    ground,
    [
      [0.1, 0.3],
      [0.42, 0.7],
      [0.62, 1.7],
      [0.56, 2.9],
      [0.34, 4],
      [0.02, 4.9],
    ].map(([r, y]): V2 => [r! * size, y! * size]),
    12,
  );
}

function lamp(build: Builder, at: V2, seed: number, glows: Glow[]) {
  const { use, box, lathe } = build;
  const ground: V3 = [at[0], heightAt(...at), at[1]];
  use({ kind: KIND.solid, tone: 0.05, pivot: at, seed, lift: 0.3, move: MOVE.hop });
  lathe(
    ground,
    [
      [0.11, 0],
      [0.1, 0.2],
      [0.04, 0.28],
      [0.04, 1.7],
    ],
    6,
  );
  use({ kind: KIND.lamp, tone: 0.9 });
  box([ground[0], ground[1] + 1.7, ground[2]], [0.21, 0.3, 0.21], { taper: 1.45 });
  use({ kind: KIND.solid, tone: 0.05 });
  box([ground[0], ground[1] + 2, ground[2]], [0.4, 0.15, 0.4], { taper: 0.3 });
  glows.push({
    at: [ground[0], ground[1] + 1.8, ground[2]],
    reach: 2.7,
    seed: seed * 0.5,
    power: 1.3,
  });
}

function neighbour(build: Builder, at: V2, size: number) {
  const { use, lathe, blob } = build;
  const ground: V3 = [at[0], heightAt(...at), at[1]];
  use({ kind: KIND.figure, tone: 0, pivot: at, seed: 0, lift: 0.9, move: MOVE.hop });
  lathe(
    ground,
    [
      [0.2 * size, 0],
      [0.17 * size, 0.5 * size],
      [0.05 * size, 0.78 * size],
    ],
    8,
  );
  blob([ground[0], ground[1] + 0.74 * size, ground[2]], 0.13 * size, 1, 10);
}

/** A flat silhouette riding along x: strokes and rings in its own plane. */
function cyclist(build: Builder, z: number) {
  const { use, quad, blob } = build;
  use({ kind: KIND.figure, tone: 0, pivot: [0, z], seed: 0, lift: 1.5, move: MOVE.ride });
  const stroke = (a: V2, b: V2, width: number) => {
    const [dx, dy] = [b[0] - a[0], b[1] - a[1]];
    const length = Math.hypot(dx, dy);
    const [nx, ny] = [(-dy / length) * (width / 2), (dx / length) * (width / 2)];
    quad(
      [
        [a[0] - nx, a[1] - ny, z],
        [b[0] - nx, b[1] - ny, z],
        [b[0] + nx, b[1] + ny, z],
        [a[0] + nx, a[1] + ny, z],
      ],
      { outlined: false },
    );
  };
  const wheel = (x: number) => {
    const spot = (k: number): V2 => {
      const angle = (k / 14) * Math.PI * 2;
      return [x + Math.cos(angle) * 0.34, 0.36 + Math.sin(angle) * 0.34];
    };
    for (let k = 0; k < 14; k++) stroke(spot(k), spot(k + 1.15), 0.075);
  };
  wheel(-0.5);
  wheel(0.5);
  for (const [a, b, width] of [
    [[-0.5, 0.36], [-0.18, 0.84], 0.07],
    [[-0.18, 0.78], [0.36, 0.8], 0.07],
    [[-0.05, 0.36], [0.36, 0.8], 0.07],
    [[-0.5, 0.36], [-0.05, 0.36], 0.07],
    [[-0.18, 0.84], [-0.05, 0.36], 0.07],
    [[0.5, 0.36], [0.34, 0.98], 0.07],
    [[0.34, 0.98], [0.5, 1.02], 0.07],
    [[-0.18, 0.94], [0.1, 0.72], 0.17],
    [[0.1, 0.74], [0, 0.32], 0.12],
    [[-0.2, 0.9], [0.08, 1.42], 0.28],
    [[0.06, 1.36], [0.42, 1.04], 0.1],
  ] as const) {
    stroke(a, b, width);
  }
  blob([0.17, 1.42, z], 0.15, 1, 10);
}

/** A point `r` from the middle of a flat shape. */
const around = (angle: number, r: number): V3 => [Math.cos(angle) * r, Math.sin(angle) * r, 0];

function cloud({ use, blob }: Builder, [x, y, z]: V3, size: number, seed: number) {
  use({ kind: KIND.cloud, tone: 1, pivot: [x, z], seed, lift: 0, move: MOVE.drift });
  for (const [dx, dy, r] of [
    [-3.4, 0, 1.5],
    [-1.4, 0.2, 2.4],
    [1.2, 0.1, 2],
    [3.3, 0, 1.3],
  ] as const) {
    blob([x + dx * size, y + dy * size, z], r * size, 0.62, 20);
  }
}

/** Adds the birds, clouds, stars and the sky's own wall. */
export function buildSky(build: Builder) {
  const { use, corner, quad } = build;
  cloud(build, [-27, 13.6, -30], 0.85, 0.2);
  cloud(build, [30, 15, -34], 0.7, 0.7);

  for (let i = 0; i < 6; i++) {
    use({ kind: KIND.letter, tone: 0, pivot: [0, 0], seed: i / 6, move: MOVE.fly, lift: 0 });
    for (const side of [-1, 1]) {
      for (const [x, y, z] of [
        [0, 0, 0.12],
        [0, 0, -0.14],
        [side * 0.75, 0, -0.1],
      ] as const) {
        corner([x, y, z], [0, 1, 0], [x, z]);
      }
    }
  }

  const FAR = -58;
  for (let i = 1; i <= 90; i++) {
    const x = (scatter(i, 2) - 0.5) * 128;
    const y = -4 + scatter(i, 3) * 52;
    const size = 0.16 + scatter(i, 5) ** 4 * 0.62;
    use({ kind: KIND.star, tone: 1, pivot: [x, FAR], seed: scatter(i, 7), move: MOVE.twinkle });
    // Four points, thin at the waist
    for (let k = 0; k < 4; k++) {
      const tip = (k / 4) * Math.PI * 2;
      const waist = size * 0.24;
      for (const spot of [
        around(tip - Math.PI / 4, waist),
        around(tip, size),
        around(tip + Math.PI / 4, waist),
        [0, 0, 0] as V3,
        around(tip - Math.PI / 4, waist),
        around(tip + Math.PI / 4, waist),
      ]) {
        corner(spot, [0, 0, 1], [spot[0], spot[1]], [x, y, FAR, -1]);
      }
    }
  }

  use({ kind: KIND.sky, tone: 1, pivot: [0, 0], seed: 0, move: MOVE.still });
  const turns = 32;
  const radius = 260;
  for (let k = 0; k < turns; k++) {
    const spot = (q: number, y: number): V3 => {
      const angle = (q / turns) * Math.PI * 2 + Math.PI / 2;
      return [Math.cos(angle) * radius, y, Math.sin(angle) * radius];
    };
    const width = 2 * radius * Math.sin(Math.PI / turns);
    quad([spot(k, -190), spot(k + 1, -190), spot(k + 1, 330), spot(k, 330)], {
      origin: [k * width, -190],
      outlined: false,
    });
  }
}

/** Adds everything that stands on the ground, and returns the lights that come on at night. */
export function buildTown(build: Builder) {
  const glows: Glow[] = [];
  for (const z of [7.6, 11.6, 15.2, 19.4, 24]) {
    for (const side of [-1, 1]) {
      const x = side * (AVENUE.half + 0.45);
      lamp(build, [x, z + side * 0.5], scatter(glows.length + 1, 2), glows);
    }
  }
  HOUSES.forEach((spec, index) => house(build, spec, index, glows));

  const trees: readonly (readonly [number, number, number])[] = [
    [-3.1, 12, 0.6],
    [3.1, 12.1, 0.64],
    [-5.7, 9.2, 0.7],
    [5.8, 8.9, 0.76],
    [-9.2, 11.2, 0.7],
    [9.8, 12.6, 0.74],
    [-11.4, 9, 0.86],
    [11.4, 9.4, 0.78],
    [-14.6, 9.4, 0.8],
    [14.8, 11.2, 0.86],
    [-5.8, 14.8, 0.75],
    [5.9, 15, 0.7],
    [-17.6, 6.4, 0.9],
    [17.8, 5.4, 0.86],
    [-13.9, 6.6, 0.8],
    [14.2, 6.6, 0.9],
  ];
  trees.forEach(([x, z, size], i) => pollard(build, [x, z], size, scatter(i + 1, 3)));

  for (let i = 1; i <= 64; i++) {
    const side = i % 2 ? 1 : -1;
    const x = side * (15 + scatter(i, 3) * 38);
    const z = -26 + scatter(i, 5) * 60;
    const crowded = HOUSES.some(({ at }) => Math.hypot(at[0] - x, at[1] - z) < 2.2);
    if (crowded || Math.abs(x) < 15) continue;
    if (scatter(i, 7) < 0.45) poplar(build, [x, z], 0.5 + scatter(i, 2) * 0.35, scatter(i, 2));
    else pollard(build, [x, z], 0.6 + scatter(i, 2) * 0.45, scatter(i, 2));
  }

  const people: readonly V2[] = [
    [-1.2, 7.4],
    [-0.8, 7.55],
    [1.3, 9.6],
    [-1.5, 12.4],
    [1.5, 13.2],
    [1.15, 13.35],
    [-1, 18.2],
    [0.8, 22],
    [1.2, 22.2],
    [0.5, 6.5],
    [6.2, 7.4],
    [-7.4, 7.6],
  ];
  people.forEach((at, i) => neighbour(build, at, 0.68 + scatter(i + 1, 2) * 0.2));
  cyclist(build, 11);
  return glows;
}
