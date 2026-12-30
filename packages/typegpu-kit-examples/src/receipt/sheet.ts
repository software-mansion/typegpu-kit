// A ticket of receipt paper: two edges of points that keep their distances, curl as paper from a
// roll does, and catch the air. Runs on the CPU, without GPU imports

/** Units between rows; the paper is one unit wide. */
export const SPACING = 0.04;
/** Length of a ticket, from its free end to where it tears. */
export const LENGTH = 1.28;
const LAST = Math.round(LENGTH / SPACING);
/** Units of paper the head prints in one pass. */
export const BAND = 0.06;
/** Rows simulated: the ticket's, and a few of the next one's to hold it upright in the slot. */
export const ROWS = LAST + 5;
/** Rows as uploaded, with one more past each end for the spline through them. */
export const PADDED = ROWS + 2;

/** The direction paper leaves the slot at the origin: up, leaning away from the eye. */
const EXIT = [0, 0.994, -0.11] as const;
const GRAVITY = 1.5;
const ITERATIONS = 14;
/** How much of a bend is undone in each iteration. */
const STIFFNESS = 0.5;
/** Rows between the points a bend is measured over: near ones for a smooth curve, far for a stiff one. */
const SPANS = [1, 3, 6];
/** Share of the velocity kept in each step, and the air's grip on a face moving through it. */
const KEPT = 0.988;
const AIR = 7;

export type Vec3 = readonly [number, number, number];

/** How far the paper bends away from the eye per unit of length, `s` units from its free end. */
const curl = (s: number) => 0.62 + 3.4 * Math.exp(-((s / 0.16) ** 2));

export interface Hit {
  /** Units from the free end. */
  readonly s: number;
  /** Units right of the middle. */
  readonly x: number;
  readonly point: Vec3;
  readonly distance: number;
}

export type Sheet = ReturnType<typeof createSheet>;

export function createSheet() {
  const points = new Float32Array(ROWS * 6);
  const before = new Float32Array(ROWS * 6);
  /** The edge's normals, from the last step. */
  const normals = new Float32Array(ROWS * 3);
  const state = {
    /** Units of paper out of the slot. */
    feed: 0,
    /** Rows that belong to the ticket, once it is cut from the roll. */
    rows: ROWS,
    /** Whether each edge still hangs on the roll. */
    held: [true, true] as [boolean, boolean],
    grab: undefined as { s: number; x: number; target: Vec3; grip: number } | undefined,
  };

  /** Puts a row that has not left the slot where it waits. */
  const wait = (row: number, column: number) => {
    const up = state.feed - row * SPACING;
    const i = (row * 2 + column) * 3;
    points[i] = column - 0.5;
    points[i + 1] = EXIT[1] * up;
    points[i + 2] = EXIT[2] * up;
  };

  const reset = () => {
    state.feed = 0;
    state.rows = ROWS;
    state.held = [true, true];
    state.grab = undefined;
    for (let row = 0; row < ROWS; row++) {
      wait(row, 0);
      wait(row, 1);
    }
    before.set(points);
  };

  /** Whether the slot or the roll holds a point still. */
  const fixed = (row: number, column: number) =>
    state.rows === ROWS
      ? row * SPACING >= state.feed - 1e-6
      : row === state.rows - 1 && state.held[column]!;

  const weights = new Float32Array(ROWS * 2);

  /** Moves points `a` and `b` toward `length` apart, giving up to `share` of the error. */
  const keep = (a: number, b: number, length: number, share: number) => {
    const wa = weights[a]!;
    const wb = weights[b]!;
    if (wa + wb === 0) return;
    const i = a * 3;
    const j = b * 3;
    const x = points[j]! - points[i]!;
    const y = points[j + 1]! - points[i + 1]!;
    const z = points[j + 2]! - points[i + 2]!;
    const now = Math.hypot(x, y, z) || 1e-6;
    const by = ((now - length) / now / (wa + wb)) * share;
    points[i]! += x * by * wa;
    points[i + 1]! += y * by * wa;
    points[i + 2]! += z * by * wa;
    points[j]! -= x * by * wb;
    points[j + 1]! -= y * by * wb;
    points[j + 2]! -= z * by * wb;
  };

  /** Each row's normal, toward the printed side. */
  const face = () => {
    for (let row = 0; row < state.rows; row++) {
      const up = Math.max(row - 1, 0) * 6;
      const down = Math.min(row + 1, state.rows - 1) * 6;
      const at = row * 6;
      const sx = points[at + 3]! - points[at]!;
      const sy = points[at + 4]! - points[at + 1]!;
      const sz = points[at + 5]! - points[at + 2]!;
      const ux = points[up]! + points[up + 3]! - points[down]! - points[down + 3]!;
      const uy = points[up + 1]! + points[up + 4]! - points[down + 1]! - points[down + 4]!;
      const uz = points[up + 2]! + points[up + 5]! - points[down + 2]! - points[down + 5]!;
      const x = sy * uz - sz * uy;
      const y = sz * ux - sx * uz;
      const z = sx * uy - sy * ux;
      const length = Math.hypot(x, y, z) || 1;
      normals[row * 3] = x / length;
      normals[row * 3 + 1] = y / length;
      normals[row * 3 + 2] = z / length;
    }
  };

  const bend = (span: number) => {
    const reach = span * 6;
    for (let row = span; row < state.rows - span; row++) {
      const lift = (curl(row * SPACING) * (SPACING * span) ** 2) / 2;
      for (let column = 0; column < 2; column++) {
        const b = row * 2 + column;
        const wa = weights[b - 2 * span]!;
        const wb = weights[b]!;
        const wc = weights[b + 2 * span]!;
        const total = wa * 0.25 + wb + wc * 0.25;
        if (total === 0) continue;
        for (let axis = 0; axis < 3; axis++) {
          const i = b * 3 + axis;
          const middle = (points[i - reach]! + points[i + reach]!) / 2;
          const wanted = middle + normals[row * 3 + axis]! * lift;
          const by = ((wanted - points[i]!) / total) * STIFFNESS;
          points[i]! += by * wb;
          points[i - reach]! -= by * wa * 0.5;
          points[i + reach]! -= by * wc * 0.5;
        }
      }
    }
  };

  /** The paper at `s` and `x`. */
  const at = (s: number, x: number): [number, number, number] => {
    const row = Math.min(Math.max(s / SPACING, 0), state.rows - 1.001);
    const i = Math.floor(row);
    const f = row - i;
    const read = (axis: number) => {
      const edge = (column: number) =>
        points[(i * 2 + column) * 3 + axis]! * (1 - f) +
        points[(i * 2 + 2 + column) * 3 + axis]! * f;
      return edge(0) * (0.5 - x) + edge(1) * (0.5 + x);
    };
    return [read(0), read(1), read(2)];
  };

  /** How much farther from the slot a hand pulls the paper than it reaches, in units. */
  const strain = () => {
    const { grab, feed } = state;
    if (!grab) return 0;
    const [x, y, z] = grab.target;
    return Math.hypot(x - grab.x, y, z) - (feed - grab.s);
  };

  const pull = () => {
    const { grab } = state;
    if (!grab) return;
    const now = at(grab.s, grab.x);
    const row = Math.min(Math.max(grab.s / SPACING, 0), state.rows - 1.001);
    const i = Math.floor(row);
    const f = row - i;
    const shares = [
      (1 - f) * (0.5 - grab.x),
      (1 - f) * (0.5 + grab.x),
      f * (0.5 - grab.x),
      f * (0.5 + grab.x),
    ];
    const { target } = grab;
    // Paper hardly stretches: held by the roll, it stops a little past its reach
    const over = state.rows === ROWS ? strain() : 0;
    const from = [grab.x, 0, 0];
    const reach = over > 0.02 ? (state.feed - grab.s + 0.02) / (state.feed - grab.s + over) : 1;
    const total = shares.reduce((sum, w) => sum + w * w, 0);
    for (let k = 0; k < 4; k++) {
      const b = i * 2 + k;
      if (weights[b] === 0) continue;
      const by = (shares[k]! / total) * grab.grip;
      for (let axis = 0; axis < 3; axis++) {
        points[b * 3 + axis]! +=
          (from[axis]! + (target[axis]! - from[axis]!) * reach - now[axis]!) * by;
      }
    }
  };

  reset();

  return {
    state,
    reset,
    at,
    strain,

    /** Cuts the ticket from the roll at the slot, still held by its edges until `release`. */
    cut() {
      state.rows = Math.min(Math.max(Math.floor(state.feed / SPACING + 1e-3), 3), LAST) + 1;
    },

    /** Lets an edge go, 0 the left one, with a flick up. */
    release(column: 0 | 1) {
      state.held[column] = false;
    },

    /** Adds speed to every free point, in units per second along `push` at `s` 0, less farther on. */
    flick(push: Vec3, dt: number) {
      for (let row = 0; row < state.rows; row++) {
        const share = 1 - row / state.rows;
        for (let column = 0; column < 2; column++) {
          if (fixed(row, column)) continue;
          for (let axis = 0; axis < 3; axis++) {
            before[(row * 2 + column) * 3 + axis]! -= push[axis]! * dt * share;
          }
        }
      }
    },

    /** Moves the paper by one step of `dt` seconds in air blowing at `wind`. */
    step(dt: number, wind: Vec3, gravity = GRAVITY) {
      face();
      for (let row = 0; row < state.rows; row++) {
        const n = row * 3;
        for (let column = 0; column < 2; column++) {
          const b = row * 2 + column;
          const i = b * 3;
          if (fixed(row, column)) {
            weights[b] = 0;
            if (state.rows === ROWS) wait(row, column);
            before[i] = points[i]!;
            before[i + 1] = points[i + 1]!;
            before[i + 2] = points[i + 2]!;
            continue;
          }
          weights[b] = 1;
          const vx = ((points[i]! - before[i]!) / dt) * KEPT;
          const vy = ((points[i + 1]! - before[i + 1]!) / dt) * KEPT;
          const vz = ((points[i + 2]! - before[i + 2]!) / dt) * KEPT;
          const nx = normals[n]!;
          const ny = normals[n + 1]!;
          const nz = normals[n + 2]!;
          const through = (wind[0] - vx) * nx + (wind[1] - vy) * ny + (wind[2] - vz) * nz;
          const push = through * Math.min(AIR * dt, 0.5);
          before[i] = points[i]!;
          before[i + 1] = points[i + 1]!;
          before[i + 2] = points[i + 2]!;
          points[i]! += (vx + nx * push) * dt;
          points[i + 1]! += (vy + ny * push - gravity * dt) * dt;
          points[i + 2]! += (vz + nz * push) * dt;
        }
      }
      const diagonal = Math.hypot(1, SPACING);
      for (let k = 0; k < ITERATIONS; k++) {
        for (const span of SPANS) bend(span);
        pull();
        for (let row = 0; row < state.rows; row++) {
          const b = row * 2;
          keep(b, b + 1, 1, 1);
          if (row === state.rows - 1) continue;
          keep(b, b + 3, diagonal, 0.9);
          keep(b + 1, b + 2, diagonal, 0.9);
          keep(b, b + 2, SPACING, 1);
          keep(b + 1, b + 3, SPACING, 1);
        }
      }
    },

    /** Where a ray first meets the ticket, or undefined. */
    hit(origin: ArrayLike<number>, direction: ArrayLike<number>): Hit | undefined {
      let best: Hit | undefined;
      const out = Math.min(state.rows - 1, Math.floor(state.feed / SPACING));
      for (let row = 0; row < out; row++) {
        const a = at(row * SPACING, -0.5);
        const right = at(row * SPACING, 0.5).map((v, k) => v - a[k]!) as [number, number, number];
        const down = at((row + 1) * SPACING, -0.5).map((v, k) => v - a[k]!) as [
          number,
          number,
          number,
        ];
        const nx = right[1] * down[2] - right[2] * down[1];
        const ny = right[2] * down[0] - right[0] * down[2];
        const nz = right[0] * down[1] - right[1] * down[0];
        const facing = nx * direction[0]! + ny * direction[1]! + nz * direction[2]!;
        if (Math.abs(facing) < 1e-6) continue;
        const from = a.map((v, k) => v - origin[k]!);
        const distance = (from[0]! * nx + from[1]! * ny + from[2]! * nz) / facing;
        if (distance <= 0 || (best && distance > best.distance)) continue;
        const point = a.map((_, k) => origin[k]! + direction[k]! * distance);
        const local = point.map((v, k) => v - a[k]!);
        const x = local.reduce((sum, v, k) => sum + v * right[k]!, 0);
        const s = local.reduce((sum, v, k) => sum + v * down[k]!, 0) / (SPACING * SPACING);
        if (x < 0 || x > 1 || s < -0.01 || s > 1.01) continue;
        best = {
          s: (row + s) * SPACING,
          x: x - 0.5,
          point: point as unknown as Vec3,
          distance,
        };
      }
      return best;
    },

    /** Writes the rows as `PADDED` pairs of `vec4f` into `out` at `offset`, drawn on past each end. */
    write(out: Float32Array, offset: number) {
      const last = state.rows - 1;
      for (let k = 0; k < PADDED; k++) {
        const row = Math.min(Math.max(k - 1, 0), last);
        const past = k - 1 - row;
        const inner = past < 0 ? row + 1 : row - 1;
        for (let column = 0; column < 2; column++) {
          const i = (row * 2 + column) * 3;
          const j = (inner * 2 + column) * 3;
          const o = offset + (k * 2 + column) * 4;
          for (let axis = 0; axis < 3; axis++) {
            const value = points[i + axis]!;
            out[o + axis] = past === 0 ? value : 2 * value - points[j + axis]!;
          }
        }
      }
    },

    /** How much its middle turns its print toward an eye: 1 faces it, under 0 shows its back. */
    facing(eye: Vec3) {
      const row = Math.min(state.rows >> 1, state.rows - 1);
      const n = row * 3;
      const p = row * 6;
      const x = eye[0] - (points[p]! + points[p + 3]!) / 2;
      const y = eye[1] - (points[p + 1]! + points[p + 4]!) / 2;
      const z = eye[2] - (points[p + 2]! + points[p + 5]!) / 2;
      const toward = normals[n]! * x + normals[n + 1]! * y + normals[n + 2]! * z;
      return toward / (Math.hypot(x, y, z) || 1);
    },

    /** The middle of the paper, for telling when it has left the view. */
    middle: () => at(((state.rows - 1) * SPACING) / 2, 0),
  };
}
