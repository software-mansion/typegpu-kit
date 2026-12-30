import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import {
  AROUND,
  CLOTH,
  FLAT,
  flatRadius,
  PANEL,
  PARTICLES,
  RINGS,
  STEP,
  SUBSTEPS,
  type Fleet,
} from './canopy.ts';

const WORKGROUP = 64;
/** Mass of a particle, for a canopy of size 1. */
const GRAIN = CLOTH / PARTICLES;
const DT = STEP / SUBSTEPS;
/** How much shorter the tape down a seam is than the nylon beside it, which makes the gores billow. */
const TAPE = 0.955;
/** Extra nylon round the canopy, which the gores billow with. */
const FULLNESS = 1.06;

/**
 * One batch of constraints that share no particle, so a dispatch solves them at once: the step from
 * a constraint's first particle to its second, the axis its colour counts along, 0 round and 1
 * down, and the colour.
 */
const Batch = d.struct({
  around: d.i32,
  down: d.i32,
  axis: d.u32,
  stride: d.u32,
  colour: d.u32,
  /** Compliance in metres a newton while stretched, and while pushed together. */
  stretch: d.f32,
  squeeze: d.f32,
});

const batches = (['ring', 'seam', 'bias', 'cross', 'hoop bend', 'seam bend'] as const).flatMap(
  (kind) =>
    [0, 1].map((colour) => {
      const bend = kind.endsWith('bend');
      const stride = bend ? 2 : 1;
      const round = kind === 'ring' || kind === 'hoop bend';
      const diagonal = kind === 'bias' ? 1 : kind === 'cross' ? -1 : 0;
      return {
        around: round ? stride : diagonal,
        down: round ? 0 : stride,
        axis: round ? 0 : 1,
        stride,
        colour,
        // Nylon hardly stretches along its threads, gives a little on the bias, and folds easily
        stretch: bend ? 1e3 : diagonal ? 4e-4 : 0,
        squeeze: bend ? 0.09 : diagonal ? 3 : 0.7,
      };
    }),
);

/** Solves the nylon: tension along its threads and on the bias, and a little stiffness in bending. */
export function createCloth(root: TgpuRoot, fleet: Fleet) {
  const layout = tgpu.bindGroupLayout({ batch: { uniform: Batch } });
  const groups = batches.map((batch) =>
    root.createBindGroup(layout, { batch: root.createUniform(Batch, batch) }),
  );
  const { points, live, orders, air } = fleet;
  const position = points.as('mutable');
  const lived = live.as('readonly');
  const order = orders.as('readonly');

  const solve = tgpu.computeFn({
    workgroupSize: [WORKGROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const half = d.u32(PARTICLES / 2);
    const slot = std.intdiv(gid.x, half);
    if (slot >= air.$.count) return;
    const batch = layout.$.batch;
    const file = lived.$[slot];
    const k = gid.x % half;

    // Every other run of `stride` particles along the axis starts a constraint
    const line = d.u32(std.select(AROUND, AROUND / 2, batch.axis === 0));
    const minor = k % line;
    const major = std.intdiv(k, line);
    const run = std.select(major, minor, batch.axis === 0);
    const start =
      std.intdiv(run, batch.stride) * batch.stride * 2 +
      batch.colour * batch.stride +
      (run % batch.stride);
    const u = std.select(minor, start, batch.axis === 0);
    const r = std.select(start, major, batch.axis === 0);
    const r2 = d.i32(r) + batch.down;
    if (r2 >= RINGS) return;
    const u2 = d.u32(d.i32(u + AROUND) + batch.around) % AROUND;

    const base = file * PARTICLES;
    const first = base + r * AROUND + u;
    const second = base + d.u32(r2) * AROUND + u2;
    const a = position.$[first].xyz;
    const b = position.$[second].xyz;

    // The length it was cut to, on the flat pattern
    const size = order.$[file].size;
    const turn = (d.f32(batch.around) * Math.PI * 2 * FULLNESS) / AROUND;
    const ra = flatRadius(d.f32(r));
    const rb = flatRadius(d.f32(r2));
    let rest = std.sqrt(ra * ra + rb * rb - 2 * ra * rb * std.cos(turn)) * size;
    if (batch.around === 0 && u % PANEL === 0) rest *= TAPE;

    const apart = b - a;
    const length = std.max(std.length(apart), 1e-5);
    const compliance = std.select(batch.squeeze, batch.stretch, length > rest);
    // Both ends weigh the same, so each takes half of what the compliance leaves
    const inverse = 1 / (GRAIN * size * size);
    const share = inverse / (2 * inverse + compliance / (DT * DT));
    const move = apart * (((length - rest) / length) * share);
    position.$[first] = d.vec4f(a + move, 0);
    position.$[second] = d.vec4f(b - move, 0);
  });
  const solving = root.createComputePipeline({ compute: solve });
  const threads = PARTICLES / 2 / WORKGROUP;

  return {
    /** Solves every batch once for `count` canopies. */
    solve(pass: TgpuComputePass, count: number) {
      for (const group of groups)
        solving
          .with(pass)
          .with(group)
          .dispatchWorkgroups(count * threads);
    },
  };
}

/** Area of nylon a particle of ring `ring` carries, for a canopy of size 1. */
export const areaOf = (ring: number) => {
  'use gpu';
  const across = (FLAT * 0.9) / (RINGS - 1);
  return ((flatRadius(ring) * Math.PI * 2) / AROUND) * across;
};
