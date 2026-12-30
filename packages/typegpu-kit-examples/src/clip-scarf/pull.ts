// What the page asks of the rope, and what the rope tells of itself: the two records that cross
// between the CPU and the kernels

import { d } from 'typegpu';
import { ROPE } from './silk.ts';

/** Designs the rope repeats, one per handkerchief. */
export const HISTORY = 40;
export const KNOTS = ROPE + 1;

/** What the hand and the buttons ask for, written once a frame. */
export const Pull = d.struct({
  /** Where the held silk should go. */
  goal: d.vec3f,
  held: d.u32,
  /** The pointer's ray, for picking. */
  origin: d.vec3f,
  undo: d.u32,
  direction: d.vec3f,
  /** Rope the button lets peek out at rest. Below 0 it swallows the last corner. */
  home: d.f32,
  /** The slot in the button. */
  mouth: d.vec3f,
  /** How long a pull goes on by itself, in seconds. */
  momentum: d.f32,
  /** Where the copied card lies, and its design. */
  card: d.vec3f,
  copied: d.u32,
  /** Rises by 1 with each copy. */
  copies: d.u32,
  gravity: d.f32,
  time: d.f32,
  breeze: d.f32,
  /** From 0 to 1, how hard the silk lying about is blown off the stage. */
  gust: d.f32,
  /** Takes hold this far along the rope from the slot, or under the pointer at 0. */
  close: d.f32,
  /** The most rope the button pays out, for a hand that stops at something. */
  most: d.f32,
  /** The design of handkerchief `n` at `n % HISTORY`, four to a vector. */
  history: d.arrayOf(d.vec4u, HISTORY / 4),
});

export const State = d.struct({
  /** Rope paid out so far. */
  feed: d.f32,
  speed: d.f32,
  /** Rope that slips back in after a pull. */
  slip: d.f32,
  /** The number of the oldest handkerchief on the rope. */
  first: d.i32,
  /** The node held, or -1. */
  held: d.i32,
  /** Knots that have popped out of the slot. */
  popped: d.i32,
  /** Rope between the copied silk's end and the slot, its speed, and the last copy started. */
  tuck: d.f32,
  tuckSpeed: d.f32,
  copies: d.u32,
  /** How long and hard a jam has been pulled at. */
  worked: d.f32,
  hold: d.vec3f,
  /** How hard the rope strains against a knot stuck in the slot, in world units. */
  strain: d.f32,
  /** The hand's goal as the silk follows it, so that no frame rate makes it jump. */
  aim: d.vec3f,
  knots: d.arrayOf(d.vec4f, KNOTS),
  were: d.arrayOf(d.vec4f, KNOTS),
});
