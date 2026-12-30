// The silk's dimensions and what the simulation, the drawings and the page share about it

import { d, std, tgpu } from 'typegpu';

/** Nodes along a side of a handkerchief. Odd, so 3 × 3 patches cover it. */
export const SIDE = 41;
/** World units between nodes, and along a side. */
export const GAP = 0.085;
export const WIDTH = GAP * (SIDE - 1);
/** Handkerchiefs on the rope, and one more that a copied card sends into the button. */
export const ROPE = 22;
export const HANKS = ROPE + 1;
export const PER_HANK = SIDE * SIDE;
export const NODES = HANKS * PER_HANK;

/** Nodes between a corner and its knot, along each side. The tip past the knot hangs free. */
const TIED = 5;
/** Rest distance from a corner to its knot. */
export const TAIL = TIED * GAP * Math.SQRT2;
/** Rope between two knots. */
export const SPAN = WIDTH * Math.SQRT2 - 2 * TAIL;
/** Slack between a knot and the waistband that `HANGING` silk ties by its two upper corners. */
const STRAP = (SPAN - WIDTH) / 2;
/** Radius the gathered silk keeps to where it is tied. */
const GATHER = 0.075;

/** Distance two layers of silk keep. */
export const THICKNESS = 0.066;

/** Half the button's slot along x, and the folds the silk lies in there, per unit across. */
export const SLOT = 0.62;
const FOLDS = 3.1;

/** Rope that peeks out at rest. */
export const STUB = 0.95;

/** How a handkerchief is tied in: by opposite corners, or hung by its upper side. */
export const HANGING = 1;

/** A handkerchief's place on the rope, which the rope's kernel writes for every other one. */
export const Hank = d.struct({
  /** The knots at its leading and trailing end. */
  lead: d.vec3f,
  /** Rope outside the button beyond its leading knot. Below 0 it is still in the sleeve. */
  reach: d.f32,
  trail: d.vec3f,
  /** 0 hidden, 1 on the rope, 2 on its way from a card into the button. */
  live: d.u32,
  /** Where the hand holds it, and the rest point it holds. */
  hold: d.vec3f,
  held: d.u32,
  holdAt: d.vec2f,
  /** `HANGING`, or 0 for a square tied by opposite corners. */
  kind: d.u32,
  design: d.u32,
  /** Direction along the rope at its leading knot. */
  axis: d.vec3f,
  /** Rises to 1 as the oldest one dissolves. */
  fade: d.f32,
  /** Its number on the rope, or -1. */
  ordinal: d.i32,
  /** 1 in the step that lays it flat on its card. */
  fresh: d.u32,
  /** The speed the button feeds at. */
  speed: d.f32,
});
export const Hanks = d.arrayOf(Hank, HANKS);
export const Points = d.arrayOf(d.vec4f, NODES);

/** A kernel that runs once per node or patch. */
export const WORKGROUP = 64;
export const kernel = tgpu.computeFn({
  workgroupSize: [WORKGROUP],
  in: { gid: d.builtin.globalInvocationId },
});

/** Where node `node` lies on its square: columns and rows. */
export const cellOf = (node: number) => {
  'use gpu';
  const local = node % PER_HANK;
  return d.vec2u(local % SIDE, std.intdiv(local, d.u32(SIDE)));
};

/** Rest coordinates along the rope from the leading knot, and across it from its middle. */
export const alongOf = (rest: d.v2f, kind: number) => {
  'use gpu';
  if (kind === HANGING) return d.vec2f(rest.x + STRAP, rest.y - WIDTH / 2);
  return d.vec2f((rest.x + rest.y) * Math.SQRT1_2 - TAIL, (rest.y - rest.x) * Math.SQRT1_2);
};

/** Distance from `p` to the segment from `a` to `b`. */
const toSegment = (p: d.v2f, a: d.v2f, b: d.v2f) => {
  'use gpu';
  const along = b - a;
  const t = std.saturate(std.dot(p - a, along) / std.max(std.dot(along, along), 1e-6));
  return std.length(p - a - along * t);
};

/** The farthest that rest point `rest` can be from the leading knot without stretching. */
export const fromLead = (rest: d.v2f, kind: number) => {
  'use gpu';
  if (kind === HANGING) return std.length(rest) + STRAP;
  const tied = 2 * TIED * GAP;
  return toSegment(rest, d.vec2f(tied, 0), d.vec2f(0, tied)) + GATHER;
};

/** The farthest that rest point `rest` can be from the trailing knot without stretching. */
export const fromTrail = (rest: d.v2f, kind: number) => {
  'use gpu';
  if (kind === HANGING) return std.length(rest - d.vec2f(WIDTH, 0)) + STRAP;
  const tied = WIDTH - 2 * TIED * GAP;
  return toSegment(rest, d.vec2f(tied, WIDTH), d.vec2f(WIDTH, tied)) + GATHER;
};

/** The farthest that `rest` can be from the slot when the silk `out` along the rope is outside. */
export const fromSlot = (rest: d.v2f, kind: number, out: number, reach: number) => {
  'use gpu';
  if (kind === HANGING) return d.f32(out);
  // The line across the silk that lies in the slot, x + y = sum
  const sum = std.clamp((reach + TAIL) * Math.SQRT2, 0, 2 * WIDTH);
  const far = std.max(sum - WIDTH, 0);
  const near = std.min(sum, WIDTH);
  return std.max(toSegment(rest, d.vec2f(near, far), d.vec2f(far, near)), out);
};

/** Where in the folds of the slot the silk `across` the rope passes, from the slot's middle. */
export const foldAt = (across: number) => {
  'use gpu';
  return d.vec3f(std.sin(across * FOLDS) * SLOT, 0, std.cos(across * FOLDS * 2) * 0.07);
};

/** Moves `p` towards `anchor` until it is at most `most` away. */
export const within = (p: d.v3f, anchor: d.v3f, most: number) => {
  'use gpu';
  const away = p - anchor;
  const distance = std.length(away);
  return anchor + away * std.min(1, most / std.max(distance, 1e-5));
};
