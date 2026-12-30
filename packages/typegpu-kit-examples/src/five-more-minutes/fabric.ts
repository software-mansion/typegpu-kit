import { d, std } from 'typegpu';
import { ACROSS, ALONG, CELL, HEM, LAYER, SPACING, WIDTH } from './layout.ts';

/** Seconds per step, and the solver's substeps in it. */
export const STEP = 1 / 120;
export const SUBSTEPS = 10;
export const DT = STEP / SUBSTEPS;

/** Metres the filling holds the layers apart in the middle of a cell, and at a line of stitching. */
const LOFT = 0.11;
const SEWN = 0.006;

/**
 * The share of a constraint's error each of its two particles takes in one Jacobi pass, from its
 * XPBD compliance in metres per newton for unit masses. `share` divides the pass between the
 * constraints that meet at a particle. With one pass a substep, what the pass moves becomes speed,
 * so the shares a zigzag feels must stay under 4/3 in all, or it grows instead of dying out.
 */
const stiffness = (compliance: number, share: number) => share / (2 + compliance / DT ** 2);

/** Fabric barely stretches, resists shear less and bending least. */
export const STRETCH = stiffness(0, 0.32);
export const SHEAR = stiffness(1e-6, 0.14);
export const BEND = stiffness(1e-6, 0.1);
/** Constraints across 8 and 32 particles that only stop stretch carry a pull along the duvet. */
export const REACHES = [
  [8, stiffness(0, 0.08)],
  [32, stiffness(0, 0.08)],
] as const;
/**
 * The filling, as struts between the layers: one straight through at every particle, stiff where it
 * is thread, and braces to the four particles round its foot, which keep the layers from sliding.
 */
export const FILLING = {
  thread: stiffness(0, 0.4),
  strut: stiffness(2e-6, 0.36),
  brace: stiffness(3e-6, 0.12),
};

/** Loft in metres from which a cushion can turn inside out: near a seam there is no inside. */
export const INVERTS = 0.045;
/** Metres a substep eases each side of such a cushion back: little, as it becomes speed. */
export const TURN = 0.0003;

/** The column and row of a particle on its layer. */
export const rowOf = (index: number) => {
  'use gpu';
  const flat = index % LAYER;
  return d.vec2u(flat % ACROSS, std.intdiv(flat, ACROSS));
};

/** Where a particle is on a duvet spread flat over the bed, `high` metres up. */
export const bedAt = (at: d.v2u, high: number) => {
  'use gpu';
  return d.vec3f(d.f32(at.x) * SPACING - WIDTH / 2, high, HEM + d.f32(at.y) * SPACING);
};

/** How far apart the filling holds the layers at a particle. */
export const loftAt = (at: d.v2u) => {
  'use gpu';
  const cell = d.vec2f(at % CELL) / CELL;
  const dome = cell * (1 - cell) * 4;
  return SEWN + LOFT * std.pow(dome.x * dome.y, 0.55);
};

/**
 * The correction towards `other`, `flat` metres away along the fabric. Its rest length is the
 * distance between the two in the stuffed duvet, whose layers bulge by half their loft in w.
 */
export const link = (at: d.v4f, other: d.v4f, flat: number, share: number) => {
  'use gpu';
  const way = other.xyz - at.xyz;
  const far = std.max(std.length(way), 1e-6);
  const rest = std.length(d.vec2f(flat, (other.w - at.w) * 0.5));
  return way * ((share * (far - rest)) / far);
};

/** As `link`, for a constraint that only pulls. */
export const tether = (at: d.v4f, other: d.v4f, flat: number, share: number) => {
  'use gpu';
  const way = other.xyz - at.xyz;
  const far = std.max(std.length(way), 1e-6);
  const rest = std.length(d.vec2f(flat, (other.w - at.w) * 0.5));
  return way * ((share * std.max(far - rest, 0)) / far);
};

/** The correction along a brace through the filling to a neighbour of the particle opposite. */
export const brace = (at: d.v4f, other: d.v4f) => {
  'use gpu';
  const way = other.xyz - at.xyz;
  const far = std.max(std.length(way), 1e-6);
  const rest = std.length(d.vec2f(SPACING, (other.w + at.w) * 0.5));
  return way * ((FILLING.brace * (far - rest)) / far);
};

/** Whether the duvet has a particle at this column and row. */
export const inside = (i: number, j: number) => {
  'use gpu';
  return i >= 0 && j >= 0 && i < ACROSS && j < ALONG;
};

/** Moves `p` out of a contact and holds back its slip, where `carried` is how the surface moved. */
export const resist = (
  p: d.v3f,
  before: d.v3f,
  normal: d.v3f,
  depth: number,
  carried: d.v3f,
  friction: number,
) => {
  'use gpu';
  const out = p + normal * depth;
  const slip = out - before - carried;
  const along = slip - normal * std.dot(slip, normal);
  const far = std.length(along);
  return out - along * std.min(1, (friction * depth) / std.max(far, 1e-7));
};
