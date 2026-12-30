// The state of the keys that exist: the window's cells, each in the slot it keeps while the window
// moves over it

import { d, std, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { Board, CAPACITY } from './board.ts';

export const Key = d.struct({
  cap: d.vec3f,
  height: d.f32,
  ink: d.vec3f,
  speed: d.f32,
  /** Lean along the board's x and z, and how fast it changes. */
  tilt: d.vec2f,
  turn: d.vec2f,
  /** The cap's edges from the middle of its cell. */
  left: d.f32,
  right: d.f32,
  /** How much farther than one key it reaches towards the viewer. */
  deeper: d.f32,
  legend: d.u32,
  before: d.u32,
  /** How far the legend has changed from the one before, from 0 to 1. */
  change: d.f32,
  /** How strongly the legend shows, and how large and bold it is. */
  shown: d.f32,
  bold: d.f32,
  /** Which of its matter's caps it wears, and of which matter. */
  worn: d.u32,
  /** The legend that a finger typed here, and seconds it still stays. */
  glyph: d.u32,
  typed: d.f32,
  /** How deep a finger has pushed the picture in here, from 0 to 1. */
  dent: d.f32,
});

export function createCells(root: TgpuRoot, board: TgpuUniform<typeof Board>) {
  const keys = root.createMutable(d.arrayOf(Key, CAPACITY));
  /** How high each cap stands, on its own for the shaders that look at many. */
  const heights = root.createMutable(d.arrayOf(d.f32, CAPACITY));

  const slotOf = (cell: d.v2i) => {
    'use gpu';
    const size = board.$.size;
    const at = ((cell % size) + size) % size;
    return d.u32(at.y * size.x + at.x);
  };
  const cellOf = (slot: number) => {
    'use gpu';
    const size = board.$.size;
    const at = d.vec2i(d.i32(slot) % size.x, std.intdiv(d.i32(slot), size.x));
    const from = at - board.$.origin;
    return board.$.origin + (((from % size) + size) % size);
  };

  return { keys, heights, slotOf, cellOf };
}

export type Cells = ReturnType<typeof createCells>;
