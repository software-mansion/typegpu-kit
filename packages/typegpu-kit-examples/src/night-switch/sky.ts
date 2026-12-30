// What hangs over the town: clouds and birds by day, stars by night, and the wall they stand before

import { KIND, MOVE, scatter, type Builder, type V3 } from './builder.ts';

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
  // Over the switch, where only upright pictures reach
  cloud(build, [7, 25, -30], 0.9, 0.45);
  cloud(build, [-8, 32, -36], 0.62, 0.9);

  for (let i = 0; i < 6; i++) {
    use({ kind: KIND.mark, tone: 0, pivot: [0, 0], seed: i / 6, move: MOVE.fly, lift: 0 });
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
  /** A star of four points, thin at the waist. */
  const star = (x: number, y: number, size: number) => {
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
  };
  for (let i = 1; i <= 150; i++) {
    use({ kind: KIND.star, tone: 1, pivot: [0, FAR], seed: scatter(i, 7), move: MOVE.twinkle });
    const [x, y] = [(scatter(i, 2) - 0.5) * 128, -4 + scatter(i, 3) * 52];
    star(x, y, 0.2 + scatter(i, 5) ** 3 * 0.85);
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
