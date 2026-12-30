import { mat4, vec3 } from 'wgpu-matrix';
import { INNER, PART, PLINTH } from './parts.ts';
import { place, type Builder, type Material, type V3 } from './shapes.ts';

/** Width of the ink line round things in the town. */
const LINE = 0.007;
const WALL: Material = { tone: 0.8 };
const ROOF: Material = { tone: 0.3, snow: 1 };
const PANE: Material = { tone: 0.02, glow: -1 };
const DOOR: Material = { tone: 0.04 };
const PINE: Material = { tone: 0.34, snow: 0.9, line: LINE };
const GROUND: Material = { tone: -1, snow: 1 };

/** Height of the ground at x, z in the globe. */
export function landAt(x: number, z: number) {
  const hill = 0.17 * Math.exp(-((x + 0.16) ** 2 + (z + 0.3) ** 2) * 5);
  const knoll = 0.08 * Math.exp(-((x - 0.62) ** 2 + (z + 0.25) ** 2) * 9);
  return -0.47 + hill + knoll + 0.018 * Math.sin(x * 7 + 1) * Math.cos(z * 6);
}

/** How far the ground runs from the axis along an angle, to meet the glass. */
function shoreAt(angle: number) {
  let r = 0.85;
  for (let i = 0; i < 6; i++) {
    r = Math.sqrt(INNER ** 2 - landAt(Math.cos(angle) * r, Math.sin(angle) * r) ** 2);
  }
  return r;
}

function addGround(build: Builder) {
  const step = 0.01;
  build.surface(
    72,
    22,
    (u, v) => {
      const angle = -u * Math.PI * 2;
      const r = shoreAt(angle) * (1 - v);
      const [x, z] = [Math.cos(angle) * r, Math.sin(angle) * r];
      const n = [
        landAt(x - step, z) - landAt(x + step, z),
        2 * step,
        landAt(x, z - step) - landAt(x, z + step),
      ];
      return { p: [x, landAt(x, z), z], n: vec3.normalize(n), uv: [x, z] };
    },
    GROUND,
  );
  // The earth under it, against the glass
  build.surface(
    72,
    6,
    (u, v) => {
      const angle = -u * Math.PI * 2;
      const r = shoreAt(angle);
      const top = Math.asin(landAt(Math.cos(angle) * r, Math.sin(angle) * r) / INNER);
      const low = -1.25 + (top + 1.25) * v;
      const n = [Math.cos(angle) * Math.cos(low), Math.sin(low), Math.sin(angle) * Math.cos(low)];
      return { p: n.map((c) => c * INNER), n, uv: [angle * 0.8, low * INNER] };
    },
    { tone: 0.2, glow: 1 },
  );
}

/** A house with its gable to the front: walls, an overhanging roof, a door, panes and a chimney. */
function addHouse(build: Builder, x: number, z: number, yaw: number, size: V3, rise: number) {
  const [w, h, depth] = size;
  const at = place(x, landAt(x, z) - 0.03, z, yaw);
  const on = (px: number, py: number, pz: number, pitch = 0, roll = 0) =>
    mat4.multiply(at, place(px, py, pz, 0, pitch, roll));
  const foot = h + 0.03;
  build.box([w, foot, depth], { ...WALL, line: LINE }, on(0, foot / 2, 0));

  const [a, b] = [w / 2 + 0.028, depth / 2 + 0.028];
  const slopes = [
    [1, 4, 5, 2],
    [3, 0, 2, 5],
  ];
  build.solid(
    [
      [-a, 0, b],
      [a, 0, b],
      [0, rise, b],
      [-a, 0, -b],
      [a, 0, -b],
      [0, rise, -b],
    ],
    [[0, 1, 2], [4, 3, 5], ...slopes, [0, 3, 4, 1]],
    (face) => (face === 2 || face === 3 ? ROOF : WALL),
    on(0, foot - 0.004, 0),
    LINE,
  );
  const pane = w * 0.2;
  build.box([w * 0.22, h * 0.5, 0.012], DOOR, on(-w * 0.18, 0.03 + h * 0.25, depth / 2));
  build.box([pane, pane, 0.012], PANE, on(w * 0.2, 0.03 + h * 0.55, depth / 2));
  build.box([pane * 0.8, pane * 0.9, 0.012], PANE, on(0, foot + rise * 0.34, depth / 2 + 0.028));
  for (const s of [-1, 1]) {
    build.box([0.012, pane, pane], PANE, on((s * w) / 2, 0.03 + h * 0.55, depth * 0.2));
    build.box([0.012, pane, pane], PANE, on((s * w) / 2, 0.03 + h * 0.55, -depth * 0.2));
  }
  build.box(
    [0.05, 0.13, 0.05],
    { tone: 0.55, snow: 1, line: LINE },
    on(w * 0.24, foot + rise * 0.72, -depth * 0.2),
  );
}

function addChurch(build: Builder, x: number, z: number, yaw: number) {
  const at = place(x, landAt(x, z) - 0.05, z, yaw);
  const on = (px: number, py: number, pz: number) => mat4.multiply(at, place(px, py, pz));
  build.box([0.27, 0.29, 0.44], { ...WALL, line: LINE }, on(0, 0.145, -0.2));
  const [a, b, rise] = [0.165, 0.25, 0.17];
  build.solid(
    [
      [-a, 0, b],
      [a, 0, b],
      [0, rise, b],
      [-a, 0, -b],
      [a, 0, -b],
      [0, rise, -b],
    ],
    [
      [0, 1, 2],
      [4, 3, 5],
      [1, 4, 5, 2],
      [3, 0, 2, 5],
      [0, 3, 4, 1],
    ],
    (face) => (face === 2 || face === 3 ? ROOF : WALL),
    on(0, 0.285, -0.2),
    LINE,
  );
  for (const s of [-1, 1]) {
    for (const pz of [-0.32, -0.2, -0.08])
      build.box([0.012, 0.13, 0.05], PANE, on(s * 0.135, 0.16, pz));
  }
  build.box([0.17, 0.58, 0.17], { ...WALL, line: LINE }, on(0, 0.29, 0.06));
  build.box([0.075, 0.13, 0.012], DOOR, on(0, 0.1, 0.147));
  build.box([0.05, 0.11, 0.012], PANE, on(0, 0.31, 0.147));
  build.cone(
    0.047,
    0.047,
    0.012,
    { tone: 0.02 },
    mat4.multiply(on(0, 0.475, 0.143), mat4.rotationX(Math.PI / 2)),
  );
  build.cone(
    0.036,
    0.036,
    0.012,
    { tone: 1, glow: 1 },
    mat4.multiply(on(0, 0.475, 0.147), mat4.rotationX(Math.PI / 2)),
  );
  for (const [w, h] of [
    [0.008, 0.032],
    [0.026, 0.008],
  ] as const)
    build.box([w, h, 0.004], { tone: 0, glow: 1 }, on(w / 2 - 0.004, 0.471 + h / 2, 0.161));
  const c = 0.112;
  build.solid(
    [
      [-c, 0, c],
      [c, 0, c],
      [c, 0, -c],
      [-c, 0, -c],
      [0, 0.42, 0],
    ],
    [
      [0, 1, 4],
      [1, 2, 4],
      [2, 3, 4],
      [3, 0, 4],
      [3, 2, 1, 0],
    ],
    { tone: 0.3, snow: 0.8, line: LINE },
    on(0, 0.575, 0.06),
  );
  build.box([0.014, 0.12, 0.014], { tone: 0, glow: 1 }, on(0, 1.03, 0.06));
  build.box([0.07, 0.014, 0.014], { tone: 0, glow: 1 }, on(0, 1.05, 0.06));
}

function addPine(build: Builder, x: number, z: number, size: number) {
  const y = landAt(x, z) - 0.02;
  build.cone(0.022 * size, 0.018 * size, 0.09 * size, { tone: 0.05 }, place(x, y, z), 8);
  for (const [k, low] of [0.13, 0.105, 0.075].entries()) {
    build.cone(
      low * size,
      0.004,
      0.17 * size,
      PINE,
      place(x, y + (0.07 + k * 0.095) * size, z),
      14,
    );
  }
}

/** Adds the town, still in the globe, and the plinth and table it stands on. Returns where the town starts, after the sky. */
export function addTown(build: Builder) {
  build.into(PART.sky);
  // Seen from within, unrolled from the back so its dots have no seam in view
  build.surface(
    48,
    24,
    (u, v) => {
      const angle = -u * Math.PI * 2;
      const from = v * 2.5;
      const out = Math.sin(from);
      const n = [Math.cos(angle) * out, Math.sin(angle) * out, -Math.cos(from)];
      const chord = 2 * Math.sin(from / 2) * INNER;
      return {
        p: n.map((c) => c * INNER),
        n,
        uv: [Math.cos(angle) * chord, Math.sin(angle) * chord],
      };
    },
    { tone: 0, glow: 1 },
  );
  const town = build.count;
  build.into(PART.town);
  addGround(build);
  addChurch(build, -0.2, -0.2, 0.32);
  addHouse(build, 0.4, -0.3, -0.35, [0.25, 0.17, 0.3], 0.16);
  addHouse(build, -0.58, 0.1, 0.62, [0.23, 0.15, 0.26], 0.15);
  addHouse(build, 0.6, 0.14, -0.7, [0.2, 0.13, 0.22], 0.13);
  addPine(build, -0.62, -0.3, 1.15);
  addPine(build, 0.6, -0.42, 1.2);
  addPine(build, 0.73, -0.12, 0.9);
  addPine(build, -0.47, 0.47, 0.62);
  return town;
}

/** The widget: a slab with a rounded front, and the collar that holds the globe. */
export function addPlinth(build: Builder) {
  build.into(PART.plinth);
  const { y, width, height, depth, corner, bevel } = PLINTH;
  const at = place(0, y, 0);
  /** The outline from the front, counter-clockwise from the right side's foot. */
  const rim = (t: number, inset: number) => {
    const [w, h] = [width / 2 - corner, height / 2 - corner];
    const quarter = Math.min(Math.floor(t * 4), 3);
    const within = t * 4 - quarter;
    // Each quarter is a corner, then the straight run after it
    const [sx, sy] = [quarter === 0 || quarter === 3 ? 1 : -1, quarter < 2 ? 1 : -1];
    const angle = (quarter + Math.min(within / 0.6, 1)) * (Math.PI / 2);
    const n = [Math.cos(angle), Math.sin(angle)] as const;
    const p = [sx * w + n[0] * (corner - inset), sy * h + n[1] * (corner - inset)];
    const run = Math.max(within - 0.6, 0) / 0.4;
    const length = quarter % 2 === 0 ? 2 * w : 2 * h;
    p[0]! += -n[1] * length * run;
    p[1]! += n[0] * length * run;
    const before = [0, 2 * w, 2 * w + 2 * h, 4 * w + 2 * h][quarter]!;
    const arc = corner * (Math.PI / 2);
    return { p, n, along: before + arc * (quarter + Math.min(within / 0.6, 1)) + length * run };
  };
  const bends = 5;
  build.surface(
    80,
    bends * 2 + 1,
    (u, v) => {
      const row = Math.round(v * (bends * 2 + 1));
      const front = row > bends;
      const turn = ((front ? row - bends - 1 : row) / bends) * (Math.PI / 2);
      const out = front ? Math.cos(turn) : Math.sin(turn);
      const ahead = front ? Math.sin(turn) : -Math.cos(turn);
      const { p, n, along } = rim(Math.min(u, 0.99999), bevel * (1 - out));
      const z = (front ? 1 : -1) * (depth / 2 - bevel) + ahead * bevel;
      return {
        p: [p[0]!, p[1]!, z],
        n: [n[0] * out, n[1] * out, ahead],
        uv: [along, z + turn * bevel * 0.5],
      };
    },
    { tone: 0.7, line: 0.009 },
    at,
  );
  const front = Array.from({ length: 80 }, (_, i) => {
    const { p } = rim(i / 80, bevel);
    return vec3.transformMat4([p[0]!, p[1]!, depth / 2], at);
  });
  build.face(front, { tone: 0, glow: 1 });
  const top = y + height / 2;
  build.cone(0.74, 0.7, 0.05, { tone: 0.5 }, place(0, top - 0.005, 0), 64);
  build.cone(0.69, 0.615, 0.2, { tone: 0.42 }, place(0, top, 0), 64);
}

/** The table, which bends up into a wall behind. */
export function addTable(build: Builder, y: number) {
  build.into(PART.table);
  const [near, back, bend, high, side] = [9, 3.2, 3, 8, 12];
  const turn = bend * (Math.PI / 2);
  const total = near + back + turn + high;
  build.surface(
    1,
    40,
    (u, v) => {
      // Rows gather in the bend
      const run =
        v < 0.1
          ? (v / 0.1) * (near + back)
          : v > 0.9
            ? total - ((1 - v) / 0.1) * high
            : near + back + ((v - 0.1) / 0.8) * turn;
      const angle = Math.min(Math.max(run - near - back, 0) / bend, Math.PI / 2);
      const p = [
        (u - 0.5) * 2 * side,
        y + (1 - Math.cos(angle)) * bend + Math.max(run - near - back - turn, 0),
        near - Math.min(run, near + back) - Math.sin(angle) * bend,
      ];
      return { p, n: [0, Math.cos(angle), Math.sin(angle)], uv: [p[0]!, run] };
    },
    { tone: 1 },
  );
}
