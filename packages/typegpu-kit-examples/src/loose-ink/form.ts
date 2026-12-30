import { d, std, tgpu } from 'typegpu';

export type Vec = readonly [number, number, number];

/** An ellipsoid melted into the ones before it, or carved out of them. */
interface Lump {
  readonly centre: Vec;
  readonly radii: Vec;
  /** Its local x, y and z axes in the form's space. */
  readonly axes: readonly [Vec, Vec, Vec];
  /** How far it melts into the others, in world units. */
  readonly melt: number;
  readonly carves?: boolean;
}

const dot = (a: Vec, b: Vec) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: Vec, b: Vec): Vec => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const unit = (a: Vec): Vec => {
  const length = Math.hypot(...a) || 1;
  return [a[0] / length, a[1] / length, a[2] / length];
};

const UPRIGHT: Lump['axes'] = [
  [1, 0, 0],
  [0, 1, 0],
  [0, 0, 1],
];
const lump = (centre: Vec, radii: Vec, melt: number): Lump => ({
  centre,
  radii,
  axes: UPRIGHT,
  melt,
});
/** A lump on each side of the body. */
const pair = ([x, y, z]: Vec, radii: Vec, melt: number) => [
  lump([x, y, z], radii, melt),
  lump([-x, y, z], radii, melt),
];
/** A flat blade from `a` to `b`, `wide` across and `thick` along `facing`. */
const blade = (
  a: Vec,
  b: Vec,
  size: { wide: number; thick: number },
  facing: Vec,
  melt: number,
  carves = false,
): Lump => {
  const along: Vec = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
  const y = unit(along);
  const x = unit(cross(y, facing));
  return {
    centre: [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2],
    radii: [size.wide, Math.hypot(...along) / 2, size.thick],
    axes: [x, y, cross(x, y)],
    melt,
    carves,
  };
};

/** A ceramic toy rabbit facing +z, sitting on y = 0: one ear up, one flopped over. */
const LUMPS: readonly Lump[] = [
  lump([0, 0.57, -0.24], [0.66, 0.57, 0.72], 0.01),
  lump([0, 0.66, 0.2], [0.46, 0.52, 0.42], 0.22),
  ...pair([0.47, 0.37, -0.1], [0.25, 0.37, 0.44], 0.05),
  ...pair([0.44, 0.1, 0.34], [0.16, 0.11, 0.3], 0.07),
  ...pair([0.17, 0.26, 0.58], [0.12, 0.24, 0.13], 0.07),
  ...pair([0.17, 0.09, 0.69], [0.13, 0.095, 0.17], 0.06),
  lump([0, 0.4, -0.98], [0.21, 0.2, 0.2], 0.03),
  lump([0, 1.24, 0.38], [0.47, 0.42, 0.46], 0.09),
  ...pair([0.24, 1.1, 0.58], [0.23, 0.2, 0.22], 0.12),
  lump([0, 1.13, 0.82], [0.14, 0.11, 0.1], 0.08),
  blade([0.16, 1.46, 0.3], [0.36, 2.52, 0.08], { wide: 0.17, thick: 0.085 }, [0.15, 0, 1], 0.09),
  blade([-0.14, 1.46, 0.32], [-0.42, 2.02, 0.24], { wide: 0.16, thick: 0.09 }, [-0.1, 0, 1], 0.09),
  blade([-0.36, 2.0, 0.24], [-0.86, 1.36, 0.42], { wide: 0.18, thick: 0.08 }, [-0.5, 0, 1], 0.08),
  blade([0.2, 1.62, 0.4], [0.36, 2.42, 0.2], { wide: 0.1, thick: 0.075 }, [0.15, 0, 1], 0.04, true),
];

/** Solid ink on the form, as spots of a radius: the eyes, then the nose. */
const SPOTS: readonly { readonly at: Vec; readonly radius: number }[] = [
  { at: [0.29, 1.3, 0.745], radius: 0.095 },
  { at: [-0.29, 1.3, 0.745], radius: 0.095 },
  { at: [0, 1.185, 0.9], radius: 0.055 },
];

/** The height of the eyes' middle, and half their height. */
export const EYES = { y: 1.28, half: 0.1 };

/** The box the form fills, with room for a cell around it. */
export const BOUNDS = { low: [-1.02, -0.1, -1.28], high: [0.86, 2.62, 1.02] } as const;

/** Distance to the form on the CPU, for its mesh and for taps. */
export function distanceAt(x: number, y: number, z: number): number {
  let all = 1e9;
  for (const { centre, radii, axes, melt, carves } of LUMPS) {
    const from: Vec = [x - centre[0], y - centre[1], z - centre[2]];
    const a = dot(from, axes[0]) / radii[0];
    const b = dot(from, axes[1]) / radii[1];
    const c = dot(from, axes[2]) / radii[2];
    const near = Math.sqrt(a * a + b * b + c * c);
    const steep = Math.hypot(a / radii[0], b / radii[1], c / radii[2]);
    const one = near < 1e-4 ? -Math.min(...radii) : (near * (near - 1)) / steep;
    const other = carves ? -all : all;
    const h = Math.max(melt - Math.abs(other - one), 0) / melt;
    const joined = Math.min(other, one) - h * h * melt * 0.25;
    all = carves ? Math.max(all, -one) + h * h * melt * 0.25 : joined;
  }
  return all;
}

const Shape = d.struct({
  centre: d.vec3f,
  melt: d.f32,
  radii: d.vec3f,
  carves: d.f32,
  x: d.vec3f,
  y: d.vec3f,
  z: d.vec3f,
});
const shapes = tgpu.const(
  d.arrayOf(Shape, LUMPS.length),
  LUMPS.map(({ centre, radii, axes, melt, carves }) => ({
    centre: d.vec3f(...centre),
    melt,
    radii: d.vec3f(...radii),
    carves: carves ? 1 : 0,
    x: d.vec3f(...axes[0]),
    y: d.vec3f(...axes[1]),
    z: d.vec3f(...axes[2]),
  })),
);
const spots = tgpu.const(
  d.arrayOf(d.vec4f, SPOTS.length),
  SPOTS.map(({ at, radius }) => d.vec4f(...at, radius)),
);

/** Distance to the form in its own space, as `distanceAt` gives it on the CPU. */
export const distanceTo = (p: d.v3f) => {
  'use gpu';
  let all = d.f32(1e9);
  for (const i of std.range(LUMPS.length)) {
    const shape = shapes.$[i];
    const from = p - shape.centre;
    const local =
      d.vec3f(std.dot(from, shape.x), std.dot(from, shape.y), std.dot(from, shape.z)) / shape.radii;
    const near = std.length(local);
    const one = (near * (near - 1)) / std.max(std.length(local / shape.radii), 1e-4);
    const melt = shape.melt;
    if (shape.carves > 0.5) {
      const h = std.max(melt - std.abs(all + one), 0) / melt;
      all = std.max(all, -one) + h * h * melt * 0.25;
    } else {
      const h = std.max(melt - std.abs(all - one), 0) / melt;
      all = std.min(all, one) - h * h * melt * 0.25;
    }
  }
  return all;
};

/** The way out of the form at `p`, a unit vector. */
export const outward = (p: d.v3f) => {
  'use gpu';
  const e = d.vec2f(1, -1) * 0.004;
  return std.normalize(
    e.xyy * distanceTo(p + e.xyy) +
      e.yyx * distanceTo(p + e.yyx) +
      e.yxy * distanceTo(p + e.yxy) +
      e.xxx * distanceTo(p + e.xxx),
  );
};

/** The eye that `p` is in, 1 or 2, or 0 outside both. */
export const eyeAt = (p: d.v3f) => {
  'use gpu';
  for (const i of std.range(2)) {
    const spot = spots.$[i];
    if (std.distance(p, spot.xyz) < spot.w) {
      return d.u32(i + 1);
    }
  }
  return d.u32(0);
};

/** How much solid ink covers the form at `p`, 0 to 1, with a glint left open in each eye. */
export const paintAt = (p: d.v3f) => {
  'use gpu';
  let ink = d.f32(0);
  for (const i of std.range(SPOTS.length)) {
    const spot = spots.$[i];
    const glint = std.distance(p, spot.xyz + d.vec3f(-0.3, 0.4, 0) * spot.w) / spot.w;
    const solid = 1 - std.step(1, std.distance(p, spot.xyz) / spot.w);
    ink = std.max(ink, solid * std.step(0.34, glint));
  }
  return ink;
};
