import {
  d,
  std,
  type StorageFlag,
  type TgpuBuffer,
  type TgpuMutable,
  type TgpuReadonly,
  type TgpuRoot,
  type TgpuUniform,
} from 'typegpu';
import { turned } from './bodies.ts';
import { bentAt, eyeAt, Stance } from './creatures.ts';
import { CELL, COLUMNS, ROWS } from './grid.ts';

/** Every letter on the page, those that never leave their lines too. */
export const LETTERS = 1408;
/** A letter that isn't there, and a time that never comes. */
export const NONE = 0xffff;
export const NEVER = 1e6;
/** What a letter is written in: ink, paper on a coloured bubble, muted, or ink while away. */
export const [INK, PAPER, MUTED, NOTE] = [0, 1, 2, 3];

/** What a letter is in the creature: one of many, of the phrase it keeps, or its eye. */
export const [ANY, PHRASE, EYE] = [0, 1, 2];

/** What the page says of a letter. */
export const Letter = d.struct({
  /** Where it is held, from the middle of its body, in pixels with y down. */
  home: d.vec2f,
  em: d.f32,
  body: d.u32,
  glyph: d.u32,
  /** When it is written, and how long after the others it lets go and comes back, in seconds. */
  born: d.f32,
  leave: d.f32,
  back: d.f32,
  tone: d.u32,
  /** `PHRASE` in the words that stay together, `EYE` for the letter that is the creature's eye. */
  part: d.u32,
  /** In a phrase, how far from its middle the letter goes to be set as text, and its cell is. */
  pens: d.vec2f,
  /** 1 when a word ends with it. */
  ends: d.u32,
});

/** Where a letter is and how it moves, in pixels, radians and seconds. */
export const Flight = d.struct({
  at: d.vec2f,
  going: d.vec2f,
  /** Where its place was a frame ago. */
  was: d.vec2f,
  angle: d.f32,
  spin: d.f32,
  size: d.f32,
  /** 1 as a touch tears it off, 0 once it holds its place again. */
  loose: d.f32,
  ink: d.f32,
  hue: d.f32,
  /** 0 as text, 1 as part of the creature. */
  tint: d.f32,
  shown: d.f32,
});

/** Where the creature's grid is: its middle, its turn, and the pixels of an em. */
export const Pose = d.struct({
  at: d.vec2f,
  going: d.vec2f,
  turn: d.vec2f,
  angle: d.f32,
  em: d.f32,
});

/** What happens to the letters. Times are in seconds. */
export const Tale = d.struct({
  now: d.f32,
  dt: d.f32,
  /** When the answer let go of its lines, and when it was called back. */
  freed: d.f32,
  called: d.f32,
  /** The pixels of a unit of the layout. */
  unit: d.f32,
  /** 1 to put held letters straight into place. */
  jump: d.f32,
  /** How present the creature is, from 0 to 1. */
  present: d.f32,
  /** How much of its note the bubble shows, from 0 to 1. */
  noted: d.f32,
  /** How whole it is, less just after a tap scattered it. */
  whole: d.f32,
  /** How hard the pointer parts the letters. */
  touch: d.f32,
  pointer: d.vec2f,
  /** How hard a tap at the pointer scatters them in this frame. */
  blow: d.f32,
  /** Seconds since a dragon began to breathe fire, and whether to its right, 1, or its left, -1. */
  breath: d.f32,
  side: d.f32,
});

export const Palette = d.struct({ deep: d.vec3f, mid: d.vec3f, light: d.vec3f, accent: d.vec3f });

/** Where a cell of the creature is on the page. */
export const Place = d.struct({
  /** In pixels. */
  at: d.vec2f,
  /** The turn of its line there, and of the letter in it, in radians. */
  row: d.f32,
  angle: d.f32,
  /** How large its letter is, beside the creature's others, and how far apart cells are. */
  wide: d.f32,
  pitch: d.f32,
});

export interface Flock {
  readonly letters: TgpuBuffer<d.WgslArray<typeof Letter>> & StorageFlag;
  readonly flights: TgpuBuffer<d.WgslArray<typeof Flight>> & StorageFlag;
  readonly pose: TgpuUniform<typeof Pose>;
  readonly stance: TgpuUniform<typeof Stance>;
  /** World units of the creature to em. */
  readonly scale: TgpuMutable<d.F32>;
  readonly fitted: TgpuReadonly<d.F32>;
  /** Where a cell is, or a place `aside` em along its row from it. */
  readonly placeOf: (cell: number, aside: number) => d.Infer<typeof Place>;
  /** Where the creature's eye is, in pixels. */
  readonly gazeAt: () => d.v2f;
}

/** The rows the letters are kept in, and the creature's place, which the matching reads too. */
export function createFlock(root: TgpuRoot): Flock {
  const pose = root.createUniform(Pose);
  const stance = root.createUniform(Stance);
  const scale = root.createMutable(d.f32, 10);
  const fitted = scale.buffer.as('readonly');
  return {
    letters: root.createBuffer(d.arrayOf(Letter, LETTERS)).$usage('storage'),
    flights: root.createBuffer(d.arrayOf(Flight, LETTERS)).$usage('storage'),
    pose,
    stance,
    scale,
    fitted,
    gazeAt: () => {
      'use gpu';
      const at = eyeAt(stance.$) * d.vec2f(1, -1) * fitted.$ * pose.$.em;
      return pose.$.at + turned(at, pose.$.turn);
    },
    placeOf: (cell, aside) => {
      'use gpu';
      const at = d.vec2f(d.f32(cell % COLUMNS), d.f32(std.intdiv(cell, COLUMNS))) + 0.5;
      const off = (at - d.vec2f(COLUMNS, ROWS) * 0.5) * CELL + d.vec2f(aside, 0);
      // The bend is in world units with y up
      const flat = d.vec2f(off.x, -off.y) / fitted.$;
      const bent = bentAt(flat, stance.$);
      const along = bentAt(flat + d.vec2f(0.05, 0), stance.$) - bent;
      const above = bentAt(flat + d.vec2f(0, 0.05), stance.$) - bent;
      const row = pose.$.angle + std.atan2(-along.y, along.x);
      const lean = 0.55 * std.atan2(above.x, above.y);
      const from = d.vec2f(bent.x, -bent.y) * fitted.$ * pose.$.em;
      // Where the bend crowds its cells, letters are smaller
      const area = std.abs(along.x * above.y - along.y * above.x);
      const room = area / std.max(std.length(along), std.length(above), 1e-4) / 0.05;
      const wide = std.clamp(room, 0.55, 1.06);
      return Place({
        at: pose.$.at + turned(from, pose.$.turn),
        row,
        angle: row + lean,
        wide,
        pitch: std.length(along) / 0.05,
      });
    },
  };
}
