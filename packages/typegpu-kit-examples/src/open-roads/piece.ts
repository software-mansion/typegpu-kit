import { history, type meshPool } from '@typegpu/kit';
import type { Inject } from '@typegpu/kit/inject';
import { d, std, tgpu, type TgpuReadonly } from 'typegpu';
import { GROUND } from './rules.ts';
import { MODELS, type ModelName } from './tiles.ts';

/** Holds each vertex's paint in x and the draw of its mesh in y, in the pool's order. */
export type Looks = TgpuReadonly<d.WgslArray<d.Vec2u>>;

/** 0, or 1 where a pass asks where a vertex was last frame. */
export const ago = tgpu.accessor(d.f32);

/** Fills the pool's vertices and, for motion, `ago`. */
export const drawnFrom =
  (pool: meshPool.MeshPool): Inject =>
  (cfg) =>
    cfg.pipe(pool.inject()).with(ago, history.temporal(0, 1));

export const modelOf = (name: ModelName) => MODELS.indexOf(name);
/** Compile-time model index lookup for shaders. */
export const model = tgpu.comptime((name: ModelName) => d.u32(MODELS.indexOf(name)));
export const NOTHING = MODELS.length;
export const SLAB = 0.1;
export const THIN = GROUND - SLAB - 0.012;

/** Turns a point or normal clockwise by `turn` quarter turns (0..3) without trig. */
export const quarterTurn = (v: d.v3f, turn: number) => {
  'use gpu';
  const t = turn & 3;
  const p = std.select(v.xz, d.vec2f(-v.z, v.x), (t & 1) !== 0);
  const q = std.select(p, d.vec2f(-p.x, -p.y), t >= 2);
  return d.vec3f(q.x, v.y, q.y);
};

/** Turns `v` by an angle around the unit vector `axis`. */
export const around = (v: d.v3f, axis: d.v3f, angle: number) => {
  'use gpu';
  const c = std.cos(angle);
  return v * c + std.cross(axis, v) * std.sin(angle) + axis * (std.dot(axis, v) * (1 - c));
};

/** One model where it stands: a building, a plant, a prop or a car. */
export const Piece = d.struct({
  position: d.vec3f,
  model: d.u32,
  tint: d.vec3f,
  across: d.f32,
  forward: d.vec3f,
  up: d.f32,
  moved: d.vec3f,
  grown: d.f32,
  size: d.f32,
});

export const nothing = () => {
  'use gpu';
  const row = Piece();
  row.model = NOTHING;
  row.forward = d.vec3f(0, 0, 1);
  row.tint = d.vec3f(1);
  row.size = 1;
  return row;
};
