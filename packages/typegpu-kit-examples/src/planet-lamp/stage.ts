import { d } from 'typegpu';

/** The globe's centre and radius. The table's top is at height 0 and the wall behind at `WALL`. */
export const GLOBE = d.vec3f(0, 1.45, 0);
export const RADIUS = 1;
export const WALL = -2.5;
/** Height of the landscape's horizon in the globe, from its centre. */
export const HORIZON = -0.3;
/** Radians of sky per unit of height in the globe, so a sunset fills it. */
export const SKY_RISE = 0.6;

/** Everything that moves, written once a frame. */
export const Stage = d.struct({
  eye: d.vec3f,
  right: d.vec3f,
  up: d.vec3f,
  ahead: d.vec3f,
  /** Half the view's width and height at one unit ahead. */
  lens: d.vec2f,
  /** Distance before which nothing stands, where rays start. */
  near: d.f32,
  time: d.f32,
  /** How bright the lamp burns, 1 when steady. */
  power: d.f32,
  /** The same for the world in the globe, which never goes quite dark. */
  inner: d.f32,
  /** How evenly the lamp lights the room: 1 throws no shadow. */
  even: d.f32,
  /** Turn of the world inside the globe, in radians, and its planet. */
  spin: d.f32,
  planet: d.i32,
  /** How far the lamp leans, in units across for one unit up. */
  rock: d.f32,
  /** How far the lander is off the ground. */
  hop: d.f32,
  /** Where the suns' light comes from in the room, and 1 while there are two. */
  first: d.vec3f,
  second: d.vec3f,
  pair: d.f32,
  /** Drawn radii of the suns in radians. */
  radii: d.vec2f,
  /** The cat: its head's place, turn and nod, its reaching paw, and how open each eye is. */
  head: d.vec3f,
  turn: d.f32,
  nod: d.f32,
  paw: d.vec3f,
  eyes: d.vec2f,
  gaze: d.vec2f,
  breath: d.f32,
  ear: d.f32,
  tail: d.f32,
});
