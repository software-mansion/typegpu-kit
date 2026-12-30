// The cat's skeleton, on the CPU: a walk, a crouch, a leap, a tail and a head that looks at things

export type Vec = readonly [number, number, number];

/** A tapered capsule of the body, melting into what is near it over `blend`. */
export interface Bone {
  readonly a: Vec;
  readonly ra: number;
  readonly b: Vec;
  readonly rb: number;
  readonly blend: number;
}

/** What the cat is doing, each part eased by its mind. Lengths are in the cat's own units. */
export interface Stance {
  /** Its heading: 0 faces right, a quarter turn faces the reader. */
  yaw: number;
  /** Turns of the walk so far, and how much of a stride it takes, from 0. */
  gait: number;
  stride: number;
  /** 0 stands tall, 1 lies flat to the ground. */
  crouch: number;
  /** Its haunches down on the ground and its chest up, from 0 to 1. */
  sit: number;
  /** Side to side of the haunches before a leap. */
  wiggle: number;
  /** 0 on its feet, 1 stretched out in the air. */
  leap: number;
  /** Height over the ground. */
  air: number;
  /** The head's own heading and tilt in the page's space, as `yaw`, and how far up it looks. */
  look: number;
  nod: number;
  tilt: number;
  /** From 0 shut to 1. */
  jaw: number;
  eyes: number;
  /** How much it has eaten, from 0. */
  belly: number;
  /** How the tail swings: its phase and how far. */
  sway: number;
  lash: number;
  /** How tightly it curls over its back, from 0. */
  tuck: number;
}

export interface Pose {
  readonly bones: Bone[];
  /** The head's middle, and the ways it faces, up and to its right. */
  readonly head: { at: Vec; forward: Vec; up: Vec; right: Vec };
}

export const HEAD = 0.5;
export const BONES = 32;
/** How far the reader looks down on the ground it walks, in radians. */
export const DOWN = 0.36;
/** A point of the cat on the page, in its units from its feet: across and up. */
export const onPage = (p: Vec) => ({ x: p[0], y: p[1] * Math.cos(DOWN) - p[2] * Math.sin(DOWN) });

const add = (a: Vec, b: Vec): Vec => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a: Vec, b: Vec): Vec => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const scale = (a: Vec, k: number): Vec => [a[0] * k, a[1] * k, a[2] * k];
const mix = (a: Vec, b: Vec, t: number): Vec => add(scale(a, 1 - t), scale(b, t));
const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
const cross = (a: Vec, b: Vec): Vec => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const unit = (a: Vec): Vec => scale(a, 1 / Math.max(1e-6, Math.hypot(...a)));

/** Where a limb's middle joint is between `from` and `to`, bent towards `way`. */
function knee(from: Vec, to: Vec, upper: number, lower: number, way: Vec): Vec {
  const line = sub(to, from);
  const far = Math.min(Math.hypot(...line), (upper + lower) * 0.999);
  const along = unit(line);
  const reach = (upper * upper - lower * lower + far * far) / (2 * far);
  const out = Math.sqrt(Math.max(0, upper * upper - reach * reach));
  const dot = way[0] * along[0] + way[1] * along[1] + way[2] * along[2];
  return add(add(from, scale(along, reach)), scale(unit(sub(way, scale(along, dot))), out));
}

/** The part of a step a foot spends on the ground. */
const GROUNDED = 0.62;
/** How far the body goes in a turn of the walk with a stride of 1. */
export const STEP = 0.95 / GROUNDED;

/** Where a foot is in its step, ahead of its hip and over the ground, at `phase` turns. */
function foot(phase: number, stride: number) {
  const t = phase - Math.floor(phase);
  if (t < GROUNDED) return { ahead: (0.5 - t / GROUNDED) * 0.95 * stride, over: 0 };
  const s = (t - GROUNDED) / (1 - GROUNDED);
  const eased = s * s * (3 - 2 * s);
  return { ahead: (eased - 0.5) * 0.95 * stride, over: Math.sin(s * Math.PI) * 0.24 * stride };
}

/** The bones and head of a cat standing at the origin. */
export function pose(s: Stance): Pose {
  const [cos, sin] = [Math.cos(s.yaw), Math.sin(s.yaw)];
  const turn = (p: Vec): Vec => [p[0] * cos - p[2] * sin, p[1] + s.air, p[0] * sin + p[2] * cos];
  const bones: Bone[] = [];
  const put = (a: Vec, ra: number, b: Vec, rb: number, blend: number) =>
    bones.push({ a: turn(a), ra, b: turn(b), rb, blend });

  const bob = Math.sin(s.gait * Math.PI * 4) * 0.025 * s.stride;
  const low = 1 - s.crouch;
  const hipsUp = lerp(lerp(0.5, 1.06, low), 0.42, s.sit) + s.crouch * 0.12 * (1 - s.sit) + bob;
  const chestUp = lerp(lerp(0.42, 1.04, low), 1.1, s.sit) - bob + s.leap * 0.12;
  const side = s.wiggle * 0.12;
  const long = 1 + s.leap * 0.22 - s.sit * 0.28;
  const hips: Vec = [-0.78 * long, hipsUp, side];
  const chest: Vec = [0.62 * long, chestUp, 0];
  const arch = 0.03 + s.sit * 0.08 - s.leap * 0.04;
  const middle = add(mix(hips, chest, 0.48), [0, arch, side * 0.3]);
  const fat = s.belly;

  put(hips, 0.31 + fat * 0.05, middle, 0.29 + fat * 0.12, 0.16);
  put(middle, 0.29 + fat * 0.12, chest, 0.33, 0.16);
  put(
    add(middle, [-0.2, -0.05 - fat * 0.16, 0]),
    0.24 + fat * 0.27,
    add(middle, [0.24, -0.07 - fat * 0.14, 0]),
    0.25 + fat * 0.23,
    0.2,
  );

  // Legs, near and far: the front pair steps half a turn after the back leg of its own side
  const paw = 0.1;
  for (const right of [1, -1]) {
    const phase = s.gait + (right > 0 ? 0 : 0.5);
    const back = foot(phase, s.stride);
    const front = foot(phase + 0.75, s.stride);
    const z = right * 0.21;

    const shoulder: Vec = add(chest, [0.04, -0.06, z]);
    const reached: Vec = [
      lerp(chest[0] + 0.1 + front.ahead + s.crouch * 0.3, chest[0] + 0.95, s.leap),
      lerp(paw + front.over, chestUp - 0.05 + right * 0.06, s.leap),
      z * 1.02,
    ];
    const elbow = knee(shoulder, reached, 0.5, 0.56, [-1, -0.1, right * 0.25]);
    put(shoulder, 0.2, elbow, 0.115, 0.1);
    put(elbow, 0.115, reached, 0.08, 0.05);
    put(reached, 0.09, add(reached, [0.14, -0.01, 0]), 0.1, 0.04);

    const hip = add(hips, [0.02, -0.04, z]);
    const planted: Vec = [
      lerp(hips[0] - 0.02 + back.ahead + s.crouch * 0.26 + s.sit * 0.42, hips[0] - 0.95, s.leap),
      lerp(paw + back.over, hipsUp - 0.22 + right * 0.05, s.leap),
      z * (1.05 + s.crouch * 0.25 + s.sit * 0.35),
    ];
    const lift = 1 - 0.75 * Math.max(s.crouch, s.sit);
    const hock = add(planted, [-0.2 + s.leap * 0.42, 0.34 * lift * (1 - s.leap) + 0.05, 0]);
    const bend = knee(hip, hock, 0.48, 0.46, [1, 0.2, right * 0.3]);
    put(hip, 0.26, bend, 0.16, 0.12);
    put(bend, 0.15, hock, 0.075, 0.06);
    put(hock, 0.075, planted, 0.08, 0.04);
    put(planted, 0.09, add(planted, [0.16, -0.01, 0]), 0.1, 0.04);
  }

  // The tail, a chain that curls up at its tip and swings from its root
  const links = 8;
  const lowered = Math.max(s.crouch * 1.4, s.leap);
  let from: Vec = add(hips, [-0.24, 0.14, 0]);
  let up = lerp(0.45, -0.35, Math.min(1, lowered)) - s.sit * 0.6;
  for (let k = 0; k < links; k++) {
    const t = k / links;
    const swing = Math.sin(s.sway - k * 0.62) * s.lash;
    up += lerp(0.16, 0.34, t) * (1 - s.leap * 0.8) * (1 + s.tuck * 0.85) + swing * 0.16;
    const to: Vec = [
      from[0] - Math.cos(up) * 0.2,
      Math.max(0.1 - s.air, from[1] + Math.sin(up) * 0.2),
      from[2] + swing * 0.12,
    ];
    put(from, lerp(0.095, 0.07, t), to, lerp(0.095, 0.07, (k + 1) / links), 0.05);
    from = to;
  }

  // The head sits ahead of the chest, lower as it stalks, and turns on its own
  const stalk = s.crouch * (1 - s.sit);
  const perch = add(chest, [
    lerp(0.5, 0.56, stalk) - s.sit * 0.22 + s.leap * 0.12,
    lerp(0.42, 0.3, stalk) + s.sit * 0.2 - s.leap * 0.1,
    0,
  ]);
  const at = turn(perch);
  bones.push({ a: turn(add(chest, [0.1, 0.1, 0])), ra: 0.27, b: at, rb: 0.25, blend: 0.18 });

  const flat = Math.cos(s.nod);
  const forward: Vec = [Math.cos(s.look) * flat, Math.sin(s.nod), Math.sin(s.look) * flat];
  const level = unit(cross(forward, [0, 1, 0]));
  const rise = cross(level, forward);
  const [ct, st] = [Math.cos(s.tilt), Math.sin(s.tilt)];
  const right = add(scale(level, ct), scale(rise, st));
  return { bones, head: { at, forward, up: cross(right, forward), right } };
}

/** The mouth of a posed cat, where it bites. */
export function mouthOf({ head }: Pose): Vec {
  return add(head.at, add(scale(head.forward, HEAD * 1.2), scale(head.up, -HEAD * 0.4)));
}
