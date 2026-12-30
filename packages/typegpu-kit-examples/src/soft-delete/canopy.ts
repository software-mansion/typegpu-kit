import { d, std, type TgpuRoot } from 'typegpu';

/** Particles round a canopy, rings from its vent to its hem, and cords, each sewn down a seam. */
export const AROUND = 96;
export const RINGS = 24;
export const SEAMS = 16;
/** Particles from one seam to the next. */
export const PANEL = AROUND / SEAMS;
export const PARTICLES = AROUND * RINGS;
/** The hem's radius laid out flat, the vent's as a share of it, and a cord's length. */
export const FLAT = 2.75;
export const VENT = 0.1;
export const CORD = 3.3;
/** Mass of a canopy of size 1, where a letter-sized file weighs 1. */
export const CLOTH = 0.22;
/** Seconds of one fixed step and the substeps in it. */
export const STEP = 1 / 120;
export const SUBSTEPS = 5;
/** Canopies near a canopy that it can bump into. */
export const NEAR = 4;
/** Corners of the triangle that carries a file, from its middle: two that hold cords, and the foot. */
export const CORNERS = [
  [-0.5, 0.86, 0],
  [0.5, 0.86, 0],
  [0, -0.8, 0],
] as const;

/** Seconds on the ground after which a canopy rests, and the gust that wakes it. */
export const REST = 7;
export const WAKE = 1.5;

export const HIDDEN = 0;
export const PARKED = 1;
export const FREE = 2;

/** What the program asks of a file: where it is parked, and what falls once it is free. */
export const Order = d.struct({
  cell: d.vec3f,
  mode: d.u32,
  /** Speed it leaves its cell with. */
  kick: d.vec3f,
  /** Whether its canopy is out of the pack. */
  open: d.u32,
  /** Where on the ground its canopy steers. */
  goal: d.vec2f,
  mass: d.f32,
  /** The canopy's size, 1 for one of `FLAT`. */
  size: d.f32,
  /** Turn about its middle as it leaves, radians a second round x and y. */
  spin: d.vec2f,
  /** How far it leans in its cell, in radians, and how large it is drawn. */
  lean: d.f32,
  scale: d.f32,
});

/** A file in the air: its triangle, and what its canopy holds. */
export const Body = d.struct({
  at: d.arrayOf(d.vec3f, 3),
  was: d.arrayOf(d.vec3f, 3),
  /** Middle of the canopy, and its radius at the hem. */
  centre: d.vec3f,
  radius: d.f32,
  /** Direction from the file to the vent. */
  axis: d.vec3f,
  /** Share of the canopy the air fills. */
  fill: d.f32,
  /** Mean velocity of the canopy. */
  drift: d.vec3f,
  /** Seconds since the file touched the ground, 0 in the air. */
  landed: d.f32,
  /** How hard the cords pull, 0 slack to 1 at rest under the file and more in a jerk. */
  pull: d.f32,
  /** The air that carries it to where it should land. */
  steer: d.vec3f,
  mode: d.u32,
  /** The nearest files it could touch, or -1, and how hard their canopies press on it, 0 to 1. */
  near: d.vec4i,
  crowd: d.f32,
  /** Seconds its canopy has been folded away, 0 while it is out. */
  stowed: d.f32,
});

/** The air, the pointer's gust through it, and the pull of the ground. */
export const Air = d.struct({
  wind: d.vec3f,
  time: d.f32,
  /** A ray through the picture, and the speed the pointer pushes the air round it with. */
  start: d.vec3f,
  density: d.f32,
  along: d.vec3f,
  reach: d.f32,
  gust: d.vec3f,
  gravity: d.f32,
  /** Files in `live`. */
  count: d.u32,
});

/** The pointer's hold: on a file, on a canopy, or on nothing. */
export const Hand = d.struct({
  start: d.vec3f,
  /** The file it is over, or -1. */
  file: d.i32,
  along: d.vec3f,
  /** 1 while it holds the canopy rather than the file. */
  cloth: d.u32,
  /** Where along the ray a held file hangs. */
  depth: d.f32,
  /** Counts grabs, so a kernel picks a particle once for each. */
  grab: d.u32,
});

/** A hand that holds nothing. */
export const NOTHING: d.Infer<typeof Hand> = {
  start: d.vec3f(),
  file: -1,
  along: d.vec3f(0, 0, -1),
  cloth: 0,
  depth: 0,
  grab: 0,
};

/** What the hold took: a particle, its depth along the ray, and the grab it belongs to. */
export const Grip = d.struct({ particle: d.i32, depth: d.f32, grab: d.u32 });

/** Radius of ring `ring` laid out flat, for a canopy of size 1. */
export const flatRadius = (ring: number) => {
  'use gpu';
  return FLAT * std.mix(VENT, 1, ring / (RINGS - 1));
};

export type Fleet = ReturnType<typeof createFleet>;

/** Buffers of `files` files and their canopies. */
export function createFleet(root: TgpuRoot, files: number) {
  const cloth = files * PARTICLES;
  return {
    files,
    orders: root.createBuffer(d.arrayOf(Order, files)).$usage('storage'),
    bodies: root.createBuffer(d.arrayOf(Body, files)).$usage('storage'),
    /** Files with a canopy to simulate, first `air.count` of them. */
    live: root.createBuffer(d.arrayOf(d.u32, files)).$usage('storage'),
    points: root.createBuffer(d.arrayOf(d.vec4f, cloth)).$usage('storage'),
    before: root.createMutable(d.arrayOf(d.vec4f, cloth)),
    speeds: root.createMutable(d.arrayOf(d.vec4f, cloth)),
    normals: root.createBuffer(d.arrayOf(d.vec4f, cloth)).$usage('storage'),
    air: root.createUniform(Air),
    hand: root.createUniform(Hand, NOTHING),
    grip: root.createMutable(Grip),
  };
}
