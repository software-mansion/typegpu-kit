// What the shaders share about the picture: the board, the state of its squares and the eye

import { d, std, type TgpuRoot } from 'typegpu';
import { Board } from './layout.ts';

export const State = d.struct({
  /** Where we look from, in board units. The board is the plane z = 0. */
  eye: d.vec3f,
  /** How far the button is down, 0 to 1. */
  pushed: d.f32,
  /** How far the button has turned to its verdict, 0 to 1. */
  verified: d.f32,
  /** The drawn cursor on the board, its press and whether it shows. */
  cursor: d.vec4f,
  /** The cosine and sine of how far it has turned. */
  turn: d.vec2f,
  /** How far the robot is up behind the squares, 0 to 1. */
  robot: d.f32,
  /** How far each square's shutter is down, in x, and how green it is, in y. */
  shutters: d.arrayOf(d.vec4f, 9),
});

export const Spot = d.struct({
  /** The point from the middle of its square, and half a window's size. */
  local: d.vec2f,
  half: d.vec2f,
  /** The square's number. */
  square: d.u32,
  /** Signed distance to the window's edge and to the grid's, negative inside. */
  window: d.f32,
  grid: d.f32,
  /** How far the shutter's lower edge is under the point, positive on the shutter. */
  shut: d.f32,
});

/** Signed distance to a box around the origin. */
export const boxAt = (p: d.v2f, half: d.v2f) => {
  'use gpu';
  const q = std.abs(p) - half;
  return std.length(std.max(q, d.vec2f())) + std.min(std.max(q.x, q.y), 0);
};

export function createStage(root: TgpuRoot) {
  const board = root.createUniform(Board);
  const state = root.createUniform(State);

  /** A pixel's point on the board. */
  const onBoard = (pixel: d.v2f) => {
    'use gpu';
    return ((pixel - board.$.centre) * d.vec2f(1, -1)) / board.$.pitch;
  };

  /** What of the grid is at a point of the board. */
  const spotAt = (p: d.v2f) => {
    'use gpu';
    const place = std.clamp(std.floor(p + 1.5), d.vec2f(), d.vec2f(2));
    const local = p + 1 - place;
    const half = (1 - board.$.gutter) / 2;
    const square = d.u32(place.y * 3 + place.x);
    const down = state.$.shutters[square]!.x;
    return Spot({
      local,
      half,
      square,
      window: boxAt(local, half),
      grid: boxAt(p, d.vec2f(1.5) + board.$.gutter / 2),
      shut: local.y - half.y * (1 - 2 * down),
    });
  };

  return { board, state, onBoard, spotAt };
}
export type Stage = ReturnType<typeof createStage>;
