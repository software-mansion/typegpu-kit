// What the cloth and the balls share on the GPU: their schemas, buffers and orders

import { d, tgpu, type TgpuRoot } from 'typegpu';
import { KEYS, type Layout } from './layout.ts';

/** Nodes along each side of a fabric's grid. One fewer divides by `SPRING_EVERY`. */
export const SIDE = 64;
export const NODES = SIDE * SIDE;
/** Nodes of the hem from one coil spring to the next. */
export const SPRING_EVERY = 7;
export const SPRINGS = ((SIDE - 1) * 4) / SPRING_EVERY;
export const BALLS = 16;
/** Landings a ball knows its orders for in advance. */
export const HOPS = 8;
/** Steps a second. The solver takes one iteration in each. */
export const RATE = 960;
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
  /** The key it flies to, or -1. */
  goal: d.i32,
  /** 1 from a landing to the launch that follows. */
  riding: d.u32,
  hops: d.u32,
  /** Turn of its face about the vertical axis. */
  yaw: d.f32,
  spare: d.f32,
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
  /** A point to look at, with w 1 while it matters more than where the ball goes. */
  gaze: d.vec4f,
  /** After each landing: what to do, the key, the tick to land there, and the landing it is for. */
  next: d.arrayOf(d.vec4f, HOPS),
});

export const World = d.struct({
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
  /** Ticks simulated before this frame. */
  tick: d.u32,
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

/** Node positions on a flat unit disc in x and y, with z 1 on the hem and w 1 at a coil. */
export function flatDisc(): d.v4f[] {
  const last = SIDE - 1;
  const flat = Array.from({ length: NODES }, (_, i) => {
    const column = i % SIDE;
    const row = Math.floor(i / SIDE);
    const [x, z] = onDisc((column / last) * 2 - 1, (row / last) * 2 - 1);
    const hem = column === 0 || row === 0 || column === last || row === last;
    return d.vec4f(x, z, hem ? 1 : 0, 0);
  });
  for (let k = 0; k < SPRINGS; k++) flat[hemNode(k * SPRING_EVERY)]!.w = 1;
  return flat;
}

/** Predicted positions, read from the last step and written for the next. */
export const swap = tgpu.bindGroupLayout({
  from: { storage: d.arrayOf(d.vec4f), access: 'readonly' },
  into: { storage: d.arrayOf(d.vec4f), access: 'mutable' },
});

export function createState(root: TgpuRoot) {
  const count = NODES * KEYS;
  const disc = flatDisc();
  const flat = root.createReadonly(d.arrayOf(d.vec4f, NODES), disc);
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

    arrange({ keys }: Layout) {
      places.write(
        keys.map(({ x, z, radius }) => ({ at: d.vec4f(x, 0, z, radius), pulse: d.vec4f() })),
      );
    },
  };
}

export type State = ReturnType<typeof createState>;
