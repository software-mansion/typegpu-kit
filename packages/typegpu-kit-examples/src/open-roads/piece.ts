import { d, std } from 'typegpu';
import { GROUND } from './rules.ts';
import { MODELS, type ModelName } from './tiles.ts';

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

/** One model where it stands: a tile, a building, a plant or a car. */
export const Piece = d.struct({
  position: d.vec3f,
  model: d.u32,
  /**
   * The colour of its tinted parts. On a tile, the crop that grows there, whether its rows run
   * along z, and how far it has grown.
   */
  tint: d.vec3f,
  yaw: d.f32,
  /** How far its nose points up, in radians. */
  pitch: d.f32,
  across: d.f32,
  up: d.f32,
  /** How far it has grown, or how far a tile's road is out of the grass, from 0 to 1. */
  grown: d.f32,
  /** How far it has come since the last frame, for the motion that TAA follows. */
  moved: d.vec3f,
  /** How wide it is once grown. On a tile, how steep the ground is. */
  size: d.f32,
});

export const nothing = () => {
  'use gpu';
  const row = Piece();
  row.model = NOTHING;
  return row;
};
