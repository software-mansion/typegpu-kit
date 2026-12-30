import { d } from 'typegpu';
import { SWATCHES } from './layout.ts';
import { BEADS } from './story.ts';

/** What the shaders know of the sheet this frame. Places are in the layout's units, y down. */
export const Sheet = d.struct({
  unit: d.f32,
  time: d.f32,
  field: d.f32,
  upright: d.f32,
  origin: d.vec2f,
  size: d.vec2f,
  panel: d.vec4f,
  poster: d.vec4f,
  /** The sun's centre in the field from 0 to 1, its radius, and how much of it is up, in radii. */
  sun: d.vec2f,
  disc: d.f32,
  rim: d.f32,
  /** The sun's angle over the horizon in radians, and the eye's height in kilometres. */
  rise: d.f32,
  height: d.f32,
  /** How open the loupe is, how green the rim, and what is left of its time from 1 to 0. */
  loupe: d.f32,
  green: d.f32,
  left: d.f32,
  /** The loupe in the field: its middle, its radius now and its radius once open. */
  glass: d.vec4f,
  dropper: d.vec2f,
  /**
   * How far each strip's knob is along, with the full stop's radius last; which one is held, with
   * 1 last while the picked colour is the green.
   */
  knobs: d.vec4f,
  held: d.vec4f,
  /** The poster's full stop: its middle, how far it is filled and how far its ripple has run. */
  stop: d.vec4f,
  /** The boxes of the comment and of the answer to it, and how far each has opened. */
  note: d.vec4f,
  answer: d.vec4f,
  noted: d.f32,
  answered: d.f32,
  /** The pointer of the idle hand: its tip, how visible it is and how far it is pressed. */
  hand: d.vec4f,
  /** Beads in the air: middle and radius. */
  beads: d.arrayOf(d.vec4f, BEADS),
  /** Each bead's way, for its stretch. */
  ways: d.arrayOf(d.vec4f, BEADS),
  /** Where in the field a bead that leaves this frame takes its colour, 1 if it does, 1 if green. */
  taken: d.arrayOf(d.vec4f, BEADS),
  /** How far each swatch is still ringing from a bead, and 1 where it holds one. */
  rung: d.arrayOf(d.vec4f, SWATCHES),
});
