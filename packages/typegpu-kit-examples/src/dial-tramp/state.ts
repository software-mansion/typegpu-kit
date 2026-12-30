// What the cloth and the balls share on the GPU: their schemas, buffers and orders

import { d, tgpu, type TgpuRoot } from 'typegpu';
import { KEYS, type Layout } from './layout.ts';

/** Nodes along each side of a fabric's grid. One fewer divides by `SPRING_EVERY`. */
export const SIDE = 64;
export const NODES = SIDE * SIDE;
/** Nodes of the hem from one coil spring to the next. */
export const SPRING_EVERY = 7;
export const SPRINGS = ((SIDE - 1) * 4) / SPRING_EVERY;
export const BALLS = 13;
/** Landings a ball knows its orders for in advance. */
export const HOPS = 8;
/** Steps a second. The solver takes one iteration in each. */
export const RATE = 1920;
export const STEP = 1 / RATE;

export const Place = d.struct({
  /** The fabric's middle in x, y and z, and its radius. */
  at: d.vec4f,
  /** Upward acceleration of the whole fabric, how lit the key is, and damping added to it. */
  pulse: d.vec4f,
});

export const Ball = d.struct({
  position: d.vec3f,
  radius: d.f32,
  velocity: d.vec3f,
  /** From 0 for a ball that is away to 1. */
  size: d.f32,
  /** The world point its eyes are on. */
  gaze: d.vec3f,
  /** How wide its eyes are open, 1 at rest. */
  wide: d.f32,
  /** The axis of its somersault, and the seconds the flight lasts, 0 for none. */
  flip: d.vec4f,
  /** Seconds since it last touched anything. */
  air: d.f32,
  /** How flat it is, and how fast that changes. */
  squash: d.f32,
  squashing: d.f32,
  /** The speed of its last landing. */
  impact: d.f32,
  /** The spawn it follows, and its landings since then. */
  stamp: d.u32,
  landings: d.u32,
  /** The key it landed on last, or -1. */
  key: d.i32,
  /** The key it flies to, -1 for none, or -2 as it leaves for good. */
  goal: d.i32,
  /** 1 from a landing to the launch that follows. */
  riding: d.u32,
  hops: d.u32,
  /** The tick its flight is timed to end at, 0 for none. */
  due: d.f32,
});

/** What a ball does when it leaves a key. */
export const GO = { free: 0, key: 1, stay: 2, away: 3 } as const;

export const Order = d.struct({
  /** Where and how fast a ball starts when `stamp` changes. */
  position: d.vec3f,
  stamp: d.u32,
  velocity: d.vec3f,
  /** 0 keeps the ball away. */
  live: d.f32,
  /** The point a finger holds the ball at, with w 1 while it does. */
  hold: d.vec4f,
  /**
   * A point to look at, with w 1 while it matters more than where the ball goes,
   * and 2 while it also startles the ball. */
  gaze: d.vec4f,
  /** After each landing: what to do, the key, the tick to land there, and the landing it is for. */
  next: d.arrayOf(d.vec4f, HOPS),
});

export const World = d.struct({
  /** The viewer's eye, which a ball with nothing else to see looks at. */
  viewer: d.vec4f,
  gravity: d.f32,
  /** Stiffness of a thread, of a bend and of a coil, for a node of mass 1. */
  thread: d.f32,
  bend: d.f32,
  coil: d.f32,
  /** Rest length of the threads as a share of their length in the flat fabric. */
  taut: d.f32,
  /** Speed the fabric loses, per second. */
  drag: d.f32,
  /** Hops a flung ball makes before it settles. */
  hops: d.f32,
});

export type OrderInput = d.InferInput<typeof Order>;

/** The unit square's point `a`, `b` from -1 to 1 on the unit disc, keeping areas even. */
function onDisc(a: number, b: number): [x: number, z: number] {
  if (a === 0 && b === 0) return [0, 0];
  const wide = Math.abs(a) > Math.abs(b);
  const r = wide ? a : b;
  const angle = wide ? (Math.PI / 4) * (b / a) : Math.PI / 2 - (Math.PI / 4) * (a / b);
  return [r * Math.cos(angle), r * Math.sin(angle)];
}

/** The node `step` nodes round the hem from the grid's corner. */
export function hemNode(step: number): number {
  const last = SIDE - 1;
  const side = Math.floor(step / last) % 4;
  const along = step % last;
  if (side === 0) return along;
  if (side === 1) return along * SIDE + last;
  if (side === 2) return last * SIDE + last - along;
  return (last - along) * SIDE;
}

/** A node of the flat unit disc, with a stiffness for each of the threads that `THREADS` lists. */
export const Flat = d.struct({
  /** x and y on the disc, with z 1 on the hem and w 1 at a coil. */
  at: d.vec4f,
  threads: d.arrayOf(d.f32, 8),
  /** Shares of the ways to the nodes `REACH` threads off that sum to the fabric's two slopes. */
  slopes: d.arrayOf(d.vec2f, 8),
});

/** The neighbours that threads run to, as steps along a grid's columns and rows. */
export const THREADS = [
  [1, 0],
  [-1, 0],
  [0, 1],
  [0, -1],
  [1, 1],
  [-1, 1],
  [1, -1],
  [-1, -1],
].map(([x, y]) => d.vec2i(x!, y!));

/** Threads from a node to those its normal is read from. */
export const REACH = 2;

/** The ends of a cell's four sides and two diagonals, as corners 0 to 3 in reading order. */
const LINKS = [
  [0, 1],
  [2, 3],
  [0, 2],
  [1, 3],
  [0, 3],
  [1, 2],
] as const;

/**
 * Stiffness of a cell's six links that makes it pull alike in every direction, whatever its shape.
 * Springs along unit directions n store energy as the sum of k L² n⊗n⊗n⊗n does, and a sheet with
 * no grain has 3, 0, 1, 0, 3 for that tensor's parts, times its area. Coordinate descent finds the
 * smallest stiffnesses from 0 up that come closest.
 */
function evenly(corners: readonly d.v4f[]): number[] {
  const parts = LINKS.map(([from, to]) => {
    const x = corners[to]!.x - corners[from]!.x;
    const y = corners[to]!.y - corners[from]!.y;
    const long = Math.hypot(x, y);
    const c = x / long;
    const s = y / long;
    return { long, row: [c ** 4, 2 * c ** 3 * s, 2 * c * c * s * s, 2 * c * s ** 3, s ** 4] };
  });
  const left = [3, 0, 2, 0, 3];
  const share = LINKS.map(() => 0);
  for (let sweep = 0; sweep < 40; sweep++) {
    parts.forEach(({ row }, i) => {
      const along = row.reduce((sum, part, k) => sum + part * left[k]!, 0);
      const size = row.reduce((sum, part) => sum + part * part, 0.01);
      const next = Math.max(share[i]! + (along - 0.01 * share[i]!) / size, 0.04);
      row.forEach((part, k) => (left[k]! -= part * (next - share[i]!)));
      share[i] = next;
    });
  }
  const area = parts[4]!.long * parts[5]!.long * 0.5;
  return parts.map(({ long }, i) => (share[i]! * area) / (long * long));
}

/**
 * Weights that turn the ways to neighbours at `offsets` into slopes along x and y, exact for any
 * surface curved like a parabola, so that no crease shows where the grid folds along its diagonals.
 */
function slopesOf(offsets: readonly (readonly [number, number])[]): d.v2f[] {
  const terms = offsets.map(([x, y]) =>
    [x, y, x * x, x * y, y * y].map((t, i) => (i < 2 ? t : t * 16)),
  );
  // The normal equations, solved for the two slopes by Gauss-Jordan elimination
  const rows = [0, 1, 2, 3, 4].map((i) => [
    ...[0, 1, 2, 3, 4].map((j) =>
      terms.reduce((sum, term) => sum + term[i]! * term[j]!, i === j ? 1e-7 : 0),
    ),
    ...[0, 1, 2, 3, 4].map((j) => (i === j ? 1 : 0)),
  ]);
  for (let i = 0; i < 5; i++) {
    const lead = rows[i]!.map((value) => value / rows[i]![i]!);
    rows[i] = lead;
    for (let j = 0; j < 5; j++) {
      const share = rows[j]![i]!;
      if (j !== i) rows[j] = rows[j]!.map((value, k) => value - share * lead[k]!);
    }
  }
  const weight = (term: number[], slope: number) =>
    term.reduce((sum, value, k) => sum + value * rows[slope]![5 + k]!, 0);
  return terms.map((term) => d.vec2f(weight(term, 0), weight(term, 1)));
}

/** The flat unit disc's nodes, with threads of about stiffness 1 along the grid. */
export function flatDisc(): d.Infer<typeof Flat>[] {
  const last = SIDE - 1;
  const flat = Array.from({ length: NODES }, (_, i) => {
    const column = i % SIDE;
    const row = Math.floor(i / SIDE);
    const [x, z] = onDisc((column / last) * 2 - 1, (row / last) * 2 - 1);
    const hem = column === 0 || row === 0 || column === last || row === last;
    return { at: d.vec4f(x, z, hem ? 1 : 0, 0), threads: Array.from({ length: 8 }, () => 0) };
  });
  const within = (x: number) => Math.min(Math.max(x, 0), last);
  for (let k = 0; k < SPRINGS; k++) flat[hemNode(k * SPRING_EVERY)]!.at.w = 1;

  for (let row = 0; row < last; row++) {
    for (let column = 0; column < last; column++) {
      const first = row * SIDE + column;
      const nodes = [first, first + 1, first + SIDE, first + SIDE + 1];
      const stiff = evenly(nodes.map((node) => flat[node]!.at));
      LINKS.forEach(([from, to], i) => {
        for (const [a, b] of [
          [from, to],
          [to, from],
        ] as const) {
          const x = (b % 2) - (a % 2);
          const y = (b >> 1) - (a >> 1);
          const thread = THREADS.findIndex((step) => step.x === x && step.y === y);
          flat[nodes[a]!]!.threads[thread]! += stiff[i]! / 2;
        }
      });
    }
  }
  return flat.map((node, i) => ({
    ...node,
    slopes: slopesOf(
      THREADS.map((step) => {
        const column = within((i % SIDE) + step.x * REACH);
        const { at } = flat[within(Math.floor(i / SIDE) + step.y * REACH) * SIDE + column]!;
        return [at.x - node.at.x, at.y - node.at.y] as const;
      }),
    ),
  }));
}

/** Predicted positions, read from the last step and written for the next. */
export const swap = tgpu.bindGroupLayout({
  from: { storage: d.arrayOf(d.vec4f), access: 'readonly' },
  into: { storage: d.arrayOf(d.vec4f), access: 'mutable' },
});

export function createState(root: TgpuRoot) {
  const count = NODES * KEYS;
  const disc = flatDisc();
  const flat = root.createReadonly(d.arrayOf(Flat, NODES), disc);
  const predicted = [0, 1].map(() =>
    root.createBuffer(d.arrayOf(d.vec4f, count)).$usage('storage'),
  );
  const world = root.createUniform(World);
  const places = root.createUniform(d.arrayOf(Place, KEYS));

  return {
    count,
    /** The flat unit disc's nodes, as `flat` holds them for shaders. */
    disc,
    flat,
    predicted,
    world,
    places,
    /** Node positions, with how far the threads there are stretched in w. */
    nodes: root.createMutable(d.arrayOf(d.vec4f, count)),
    balls: root.createMutable(d.arrayOf(Ball, BALLS)),
    /** Bit `b` of a key is set while ball `b` may touch its fabric. */
    near: root.createMutable(d.arrayOf(d.u32, KEYS)),
    /** The change of each ball's velocity from the fabric since its last step, in fixed point. */
    pushes: root.createMutable(d.arrayOf(d.atomic(d.i32), BALLS * 4)),
    orders: root.createUniform(d.arrayOf(Order, BALLS)),
    ticks: root.createMutable(d.u32),

    /** Places the keys, each with the upward pull on its fabric and how lit it is. */
    dress({ keys }: Layout, pulls: ArrayLike<number>, lit: ArrayLike<number>) {
      places.write(
        keys.map(({ x, z, radius }, i) => ({
          at: d.vec4f(x, 0, z, radius),
          pulse: d.vec4f(pulls[i]!, lit[i]!, 0, 0),
        })),
      );
    },
  };
}

export type State = ReturnType<typeof createState>;
