// The donut's shape on the CPU: where a ray or something falling meets it

import { quatn, vec3n } from 'wgpu-matrix';
import { RING, TUBE } from './icing.ts';

export type Point = [number, number, number];
/** A quaternion, x y z w. */
export type Turn = number[];

/** Icing on top of the dough, about as thick as it settles. */
const COAT = 0.11;

/** A donut's place: its turn, middle and size. */
export interface Pose {
  readonly turn: Turn;
  readonly centre: Point;
  scale: number;
}

const inverse = quatn.identity();

/** `point` in the donut's own space. */
export function toOwn(pose: Pose, point: ArrayLike<number>, out: Point = [0, 0, 0]): Point {
  vec3n.sub(point as Point, pose.centre, out);
  vec3n.scale(out, 1 / pose.scale, out);
  return vec3n.transformQuat(out, quatn.conjugate(pose.turn, inverse), out);
}

export function toWorld(pose: Pose, own: ArrayLike<number>, out: Point = [0, 0, 0]): Point {
  vec3n.transformQuat(own as Point, pose.turn, out);
  vec3n.scale(out, pose.scale, out);
  return vec3n.add(out, pose.centre, out);
}

/** Distance from a point of the donut's space to its icing. */
export function distance([x, y, z]: Point) {
  return Math.hypot(Math.hypot(x, z) - RING, y) - TUBE - COAT;
}

/** A point of the torus and the way out of it, `lift` off the dough. */
export function pointAt(ring: number, tube: number, lift: number) {
  const out = RING + (TUBE + lift) * Math.cos(tube);
  const [c, s] = [Math.cos(ring), Math.sin(ring)];
  return {
    point: [out * c, (TUBE + lift) * Math.sin(tube), out * s] as Point,
    normal: [Math.cos(tube) * c, Math.sin(tube), Math.cos(tube) * s] as Point,
  };
}

const step: Point = [0, 0, 0];

/** Where a ray meets the donut, in the world, or nothing. */
export function meet(pose: Pose, origin: ArrayLike<number>, direction: ArrayLike<number>) {
  const at: Point = [origin[0]!, origin[1]!, origin[2]!];
  for (let i = 0; i < 96; i++) {
    const gap = distance(toOwn(pose, at, step)) * pose.scale;
    if (gap < 0.004) return at;
    if (gap > 40) return undefined;
    vec3n.addScaled(at, direction as Point, gap, at);
  }
  return undefined;
}
