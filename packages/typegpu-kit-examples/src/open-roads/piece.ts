import { history, passes, type meshPool } from '@typegpu/kit';
import type { Inject } from '@typegpu/kit/inject';
import { d, std, tgpu } from 'typegpu';
import { GROUND } from './rules.ts';
import { MODELS, type ModelName } from './tiles.ts';

/** Every model's meshes, each vertex with its paint and the draw it belongs to. */
export type Pool = meshPool.MeshPool<{ draw: d.U32; paint: d.U32 }>;

/** 0, or 1 where a pass asks where a vertex was last frame. */
export const ago = tgpu.accessor(d.f32);

/** What every drawing of the pool's meshes shares. */
export const drawnFrom = (pool: Pool) => ({
  color: passes.shaded,
  primitive: { cullMode: 'back' } as const,
  inject: (): Inject => (cfg) => pool.inject()(cfg).with(ago, history.temporal(0, 1)),
  indices: pool.indices,
});

export const modelOf = (name: ModelName) => MODELS.indexOf(name);
/** The model of a row that draws nothing. */
export const NOTHING = MODELS.length;

/** How much of a deck is the tile on top of it, and how far that reaches over the cards under it. */
export const SLAB = 0.1;
const LIP = 0.012;
/** The height in its mesh that a tile is cut off at as a card. */
export const THIN = GROUND - SLAB - LIP;

/** Turns a point or a normal of a model clockwise, seen from above. */
export const turned = (v: d.v3f, yaw: number) => {
  'use gpu';
  const c = std.cos(yaw);
  const s = std.sin(yaw);
  return d.vec3f(v.x * c - v.z * s, v.y, v.x * s + v.z * c);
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
  /** The colour of its tinted parts. */
  tint: d.vec3f,
  yaw: d.f32,
  /** How far its nose points up, in radians. */
  pitch: d.f32,
  across: d.f32,
  up: d.f32,
  /** How far it has grown, from 0 to 1. */
  grown: d.f32,
  /** How far it has come since the last frame, for the motion that TAA follows. */
  moved: d.vec3f,
  /** How wide it is once grown. */
  size: d.f32,
});

export const nothing = () => {
  'use gpu';
  const row = Piece();
  row.model = NOTHING;
  return row;
};
