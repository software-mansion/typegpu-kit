import { d } from 'typegpu';
import type { V3 } from './math.ts';

/** The point of the stage, on its sill, that stays put as the view closes in on it. */
export const PIVOT = d.vec3f(0.1, -0.9, -0.1);

/** Where the stage is: how far it is lifted, and how near the view has closed in on it. */
export interface Staging {
  lift: number;
  near: number;
}

const { x: px, y: py, z: pz } = PIVOT;

/** A place on the stage, in the world. */
export const toWorld = ({ lift, near }: Staging, v: V3): V3 => [
  px + (v[0] - px) * near,
  py + (v[1] - py) * near + lift,
  pz + (v[2] - pz) * near,
];

/** A place in the world, on the stage. */
export const toStage = ({ lift, near }: Staging, v: V3): V3 => [
  px + (v[0] - px) / near,
  py + (v[1] - lift - py) / near,
  pz + (v[2] - pz) / near,
];
