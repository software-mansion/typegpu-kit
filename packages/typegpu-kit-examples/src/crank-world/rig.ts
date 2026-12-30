// Figures as rows of the 1-bit kind: a frame each, with parts hung on it

import type { instances, meshPool } from '@typegpu/kit';
import type { Bit } from './bits.ts';
import type { Vec3 } from './shapes.ts';

export type Quat = [x: number, y: number, z: number, w: number];

export const IDENTITY: Readonly<Quat> = [0, 0, 0, 1];

export const times = (a: Readonly<Quat>, b: Readonly<Quat>): Quat => [
  a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
  a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
  a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
  a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
];

export const turn = (axis: 0 | 1 | 2, angle: number): Quat => {
  const q: Quat = [0, 0, 0, Math.cos(angle / 2)];
  q[axis] = Math.sin(angle / 2);
  return q;
};

export const rotated = (q: Readonly<Quat>, [x, y, z]: Vec3): Vec3 => {
  const tx = 2 * (q[1] * z - q[2] * y);
  const ty = 2 * (q[2] * x - q[0] * z);
  const tz = 2 * (q[0] * y - q[1] * x);
  return [
    x + q[3] * tx + q[1] * tz - q[2] * ty,
    y + q[3] * ty + q[2] * tx - q[0] * tz,
    z + q[3] * tz + q[0] * ty - q[1] * tx,
  ];
};

/** Blends two rotations the short way. */
export const between = (a: Readonly<Quat>, b: Readonly<Quat>, t: number): Quat => {
  const side = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] < 0 ? -t : t;
  const q = [0, 1, 2, 3].map((i) => a[i]! * (1 - t) + b[i]! * side) as Quat;
  const length = Math.hypot(...q) || 1;
  return q.map((value) => value / length) as Quat;
};

export const mix = (a: number, b: number, t: number) => a + (b - a) * t;
export const clamp = (x: number, low = 0, high = 1) => Math.min(Math.max(x, low), high);
export const smooth = (from: number, to: number, x: number) => {
  const t = clamp((x - from) / (to - from));
  return t * t * (3 - 2 * t);
};

/** Where a figure stands and what it is doing. */
export interface Pose {
  readonly at: Vec3;
  readonly turned: Readonly<Quat>;
  readonly scale: number;
  /** Where it shows, as the kind's `inside` says. */
  readonly inside: number;
  /** How strongly the screen draws it in. */
  readonly pull: number;
  /** Turns through a walk's two steps as this grows by 1. */
  readonly stride: number;
  /** How far it has got up on its legs, from 0 to 1. */
  readonly up: number;
  /** How far it turns its head, in radians. Default 0. */
  readonly look?: number;
}

/** The pose of a thing that only stands, or flies, at a point. */
export const standing = (at: Vec3, scale: number, turned: Readonly<Quat> = IDENTITY): Pose => ({
  at,
  turned,
  scale,
  inside: 0,
  pull: 0,
  stride: 0,
  up: 0,
});

export interface PartLook {
  readonly size: number | Vec3;
  readonly wrap: number;
  /** 1 for paper, 0 for ink. Default the mesh's own paint. */
  readonly tone?: number;
}

export type Bits = instances.Instances<typeof Bit>;

/** One part of a figure, placed in its frame. */
export interface Part {
  /** Places it at `at`, turned and grown by `grow`, 1 by default. */
  put(pose: Pose, at: Vec3, turned?: Readonly<Quat>, grow?: number | Vec3): void;
  /** Sets three numbers a surface of the part's own reads. */
  grain(x: number, y: number, z: number): void;
}

/** Where the screen draws figures to: a little under its middle. */
export const DRAIN: Vec3 = [0, -0.35, 0];

/** Adds a part to `bits` and returns its handle. */
export function addPart(bits: Bits, model: meshPool.Model, options: PartLook): Part {
  const size: Vec3 =
    typeof options.size === 'number'
      ? [options.size, options.size, options.size]
      : [...options.size];
  const { position, rotation, scale, pull, inside, grain } = bits.fields;
  const id = bits.add(model, {
    scale: 0,
    grain: size,
    wrap: options.wrap,
    tone: options.tone ?? -1,
  });
  return {
    grain: (x, y, z) => grain.set(id, x, y, z),
    put(pose, at, turned = IDENTITY, grow = 1) {
      const [x, y, z] = rotated(pose.turned, at);
      const s = pose.scale;
      const [gx, gy, gz] = typeof grow === 'number' ? [grow, grow, grow] : grow;
      const q = times(pose.turned, turned);
      position.set(id, pose.at[0] + x * s, pose.at[1] + y * s, pose.at[2] + z * s);
      rotation.set(id, q[0], q[1], q[2], q[3]);
      scale.set(id, size[0] * gx * s, size[1] * gy * s, size[2] * gz * s);
      pull.set(id, DRAIN[0], DRAIN[1], DRAIN[2], pose.pull);
      inside.set(id, pose.inside);
    },
  };
}
