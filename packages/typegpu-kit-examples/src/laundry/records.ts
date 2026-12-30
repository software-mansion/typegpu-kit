// What the cloth's kernels read of its knots, its pieces, its pegs and the hand on it

import { d } from 'typegpu';

/** A particle of the cloth, where two threads cross. */
export const Knot = d.struct({
  uv: d.vec2f,
  piece: d.u32,
  peg: d.u32,
  /** The particles left, right, above and below, itself where the cloth ends. */
  beside: d.vec4u,
  /** 1 on the front of a sewn piece, -1 on its back, 0 on a single cloth. */
  side: d.f32,
});

export type Knot = d.Infer<typeof Knot>;

export const Joint = d.struct({ a: d.u32, b: d.u32, rest: d.f32, give: d.f32 });
export type Joint = d.Infer<typeof Joint>;

/** How a piece moves this frame. */
export const Motion = d.struct({
  /** The middle of its top edge, where it is laid out afresh. */
  origin: d.vec3f,
  /** The share of gravity it feels. */
  gravity: d.f32,
  /** A velocity that carries it off, and how fast it takes it on, per second. */
  carry: d.vec4f,
  /** How fast the wind takes it face on and along its face, per second and metre a second. */
  sail: d.f32,
  drag: d.f32,
  /** How hard the air in a sewn piece pushes its layers apart, in metres per second squared. */
  puff: d.f32,
  /** The way a piece in the air lies: along its width, and up its height. */
  right: d.vec3f,
  up: d.vec3f,
  /** The particle at its middle. */
  middle: d.u32,
  /** 1 while it passes through a window. */
  indoors: d.f32,
  firstPeg: d.u32,
  pegs: d.u32,
  /** 1 lays it out afresh. */
  fresh: d.u32,
  /** Metres between its pegs against the cloth between them. */
  slack: d.f32,
  /** How hard a sewn piece keeps its own width and length as it hangs, per second squared. */
  shape: d.f32,
});

export const Peg = d.struct({ position: d.vec3f, holds: d.f32, uv: d.vec2f });

export const Hand = d.struct({
  at: d.vec3f,
  /** The piece it holds, or `NONE`. */
  piece: d.u32,
  /** The ray it reached along when it took hold. */
  eye: d.vec3f,
  toward: d.vec3f,
  walls: d.f32,
});
