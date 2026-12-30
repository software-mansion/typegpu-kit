// The phone the cloth lies on and the shapes standing on it, in metres: +x right, +y up, +z
// towards the viewer, with the screen at y = 0

import { d, std, type TgpuRoot } from 'typegpu';

export type V3 = [number, number, number];

/** The phone: half its width and length, its corners' radius, its thickness and its rim's radius. */
export const PHONE = { half: [0.56, 0.9], corner: 0.17, thick: 0.075, rim: 0.026 } as const;
/** Half its width and length, for shaders. */
export const PHONE_HALF = d.vec2f(0.56, 0.9);
/** The plinth under the phone, a smaller block down to the floor. */
export const PLINTH = { half: [0.27, 0.52], corner: 0.12 } as const;
/** Height of the studio floor. */
export const FLOOR = -0.56;
export const GRAVITY = 9.81;

/**
 * The cloth: particles along its width and length, metres between two of them, and how far its
 * middle lies towards the viewer. It leaves the phone's metal bare all round but in front, where it
 * hangs down.
 */
export const CLOTH = {
  columns: 128,
  rows: 256,
  spacing: 0.0083,
  thick: 0.004,
  ahead: 0.196,
} as const;
export const PARTICLES = CLOTH.columns * CLOTH.rows;
export const CLOTH_SIZE = [
  (CLOTH.columns - 1) * CLOTH.spacing,
  (CLOTH.rows - 1) * CLOTH.spacing,
] as const;

/** Simulated steps a second of the viewer's time. Slow motion makes each step shorter. */
export const STEPS = 600;

export type Kind =
  | 'clock'
  | 'weather'
  | 'camera'
  | 'maps'
  | 'photos'
  | 'folder'
  | 'notes'
  | 'coin'
  | 'music'
  | 'games'
  | 'dock'
  | 'phone'
  | 'browser'
  | 'chat'
  | 'mail';

export interface Thing {
  readonly kind: Kind;
  /** The label printed on the wallpaper under it. Default none. */
  readonly label?: string;
  /** Half its width, height and depth. */
  readonly half: V3;
  /** Radius of the corners of its face. Half its width makes a disc. */
  readonly corner: number;
  readonly mass: number;
  /** Where it stands: x and z, and what it stands on. */
  readonly at: readonly [number, number];
  readonly on?: number;
}

const COLUMN = 0.245;
const ROWS = [-0.67, -0.31, 0.045, 0.42] as const;
const column = (k: number) => (k - 1.5) * COLUMN;
const TILE = { half: [0.09, 0.09, 0.033] as V3, corner: 0.034, mass: 0.42 };

const tile = (kind: Kind, label: string, k: number, row: number): Thing => ({
  kind,
  label,
  ...TILE,
  at: [column(k), ROWS[row]],
});
const docked = (kind: Kind, k: number): Thing => ({
  kind,
  ...TILE,
  half: [0.082, 0.082, 0.032],
  mass: 0.36,
  at: [column(k) * 0.93, ROWS[3]],
  on: 0.046,
});

/** Everything on the home screen. */
export const THINGS: readonly Thing[] = [
  {
    kind: 'clock',
    label: 'Clock',
    half: [0.205, 0.11, 0.046],
    corner: 0.045,
    mass: 1.1,
    at: [(column(0) + column(1)) / 2, ROWS[0]],
  },
  {
    kind: 'weather',
    label: 'Weather',
    half: [0.205, 0.11, 0.046],
    corner: 0.045,
    mass: 1.1,
    at: [(column(2) + column(3)) / 2, ROWS[0]],
  },
  tile('camera', 'Camera', 0, 1),
  tile('maps', 'Maps', 1, 1),
  tile('photos', 'Photos', 2, 1),
  tile('folder', 'Travel', 3, 1),
  tile('notes', 'Notes', 0, 2),
  {
    kind: 'coin',
    label: 'Wallet',
    half: [0.092, 0.092, 0.02],
    corner: 0.092,
    mass: 0.4,
    at: [column(1), ROWS[2]],
  },
  tile('music', 'Music', 2, 2),
  tile('games', 'Play', 3, 2),
  { kind: 'dock', half: [0.49, 0.023, 0.085], corner: 0.023, mass: 2.6, at: [0, ROWS[3]] },
  docked('phone', 0),
  docked('browser', 1),
  docked('chat', 2),
  docked('mail', 3),
];
export const COUNT = THINGS.length;
export const COIN = THINGS.findIndex(({ kind }) => kind === 'coin');
export const DOCK = THINGS.findIndex(({ kind }) => kind === 'dock');
/** How many things can stand or fall: all but the dock's tray. */
export const PLAYERS = COUNT - 1;

/** A thing's motion. */
export const Body = d.struct({
  position: d.vec3f,
  /** How far it leans, as the cosine between its up and the world's, or a disc's plane and it. */
  upright: d.f32,
  /** Its turn from rest, a unit quaternion. */
  turn: d.vec4f,
  velocity: d.vec3f,
  /** Smoothed force pressing what is under it, in newtons. */
  load: d.f32,
  /** Angular velocity in world space. */
  spin: d.vec3f,
  /** The hardest knock since the last frame, as a change of speed. */
  knock: d.f32,
});
export const Bodies = d.arrayOf(Body, COUNT);

/** What a thing is made like, fixed. */
export const Shape = d.struct({
  half: d.vec3f,
  corner: d.f32,
  /** Inverse of the moments of inertia about its own axes. */
  ease: d.vec3f,
  mass: d.f32,
  home: d.vec3f,
  coin: d.f32,
  /** The share of the cloth's friction it feels: a polished dock glides under tiles that grip. */
  grip: d.f32,
});
export const Shapes = d.arrayOf(Shape, COUNT);

export const homeOf = ({ at, half, on = 0 }: Thing): V3 => [
  at[0],
  half[1] + on + CLOTH.thick,
  at[1],
];

export const shapes = THINGS.map((thing) => {
  const [x, y, z] = thing.half;
  const third = thing.mass / 3;
  // A disc has less of its mass in the corners than a box
  const round = thing.corner >= x ? 0.75 : 1;
  return {
    half: d.vec3f(x, y, z),
    corner: thing.corner,
    ease: d.vec3f(
      1 / (third * (y * y * round + z * z)),
      1 / (third * (x * x * round + z * z)),
      1 / (third * (x * x + y * y) * round),
    ),
    mass: thing.mass,
    home: d.vec3f(...homeOf(thing)),
    coin: thing.kind === 'coin' ? 1 : 0,
    grip: thing.kind === 'dock' ? 0.55 : 1,
  };
});

/** Everything at home, a hair above the cloth. */
export const createBodies = (root: TgpuRoot) =>
  root.createMutable(
    Bodies,
    THINGS.map((thing) => ({
      position: d.vec3f(...homeOf(thing)),
      upright: 1,
      turn: d.vec4f(0, 0, 0, 1),
      velocity: d.vec3f(),
      load: thing.mass * GRAVITY,
      spin: d.vec3f(),
      knock: 0,
    })),
  );

/** Turns `v` by the unit quaternion `q`. */
export const turned = (q: d.v4f, v: d.v3f) => {
  'use gpu';
  const t = std.cross(q.xyz, v) * 2;
  return v + t * q.w + std.cross(q.xyz, t);
};

/** Turns `v` back by the unit quaternion `q`. */
export const unturned = (q: d.v4f, v: d.v3f) => {
  'use gpu';
  const t = std.cross(v, q.xyz) * 2;
  return v + t * q.w + std.cross(t, q.xyz);
};

/** Distance to a rectangle with round corners. */
export const roundRect = (p: d.v2f, half: d.v2f, corner: number) => {
  'use gpu';
  const q = std.abs(p) - half + corner;
  return std.length(std.max(q, d.vec2f())) + std.min(std.max(q.x, q.y), 0) - corner;
};

/**
 * Distance to a rectangle with round corners pushed out along z, in `w`, and the way out of it, in
 * `xyz`.
 */
export const slabOut = (p: d.v3f, half: d.v3f, corner: number) => {
  'use gpu';
  const q = std.abs(p.xy) - half.xy + corner;
  const outer = std.max(q, d.vec2f());
  const far = std.length(outer);
  const side = std.select(d.vec2f(-1), d.vec2f(1), std.ge(p.xy, d.vec2f()));
  const flat = far + std.min(std.max(q.x, q.y), 0) - corner;
  let along = std.select(d.vec2f(0, 1), d.vec2f(1, 0), q.x > q.y);
  if (far > 1e-6) {
    along = outer / far;
  }
  const deep = std.abs(p.z) - half.z;
  const front = std.select(-1, d.f32(1), p.z >= 0);
  if (flat > 0 && deep > 0) {
    const apart = std.length(d.vec2f(flat, deep));
    return d.vec4f(d.vec3f(along * side * flat, front * deep) / apart, apart);
  }
  if (flat > deep) {
    return d.vec4f(along * side, 0, flat);
  }
  return d.vec4f(0, 0, front, deep);
};

/** `slabOut` for a slab lying flat, its corners round seen from above. */
export const plateOut = (p: d.v3f, half: d.v3f, corner: number) => {
  'use gpu';
  const out = slabOut(p.xzy, half.xzy, corner);
  return d.vec4f(out.xzy, out.w);
};
