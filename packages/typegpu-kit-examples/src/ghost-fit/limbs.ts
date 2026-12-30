// The unseen body on the GPU: its cones and bones over a frame's steps, and what cloth feels of them

import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { BLEND, Bone, BONES, Cone, CONES, FLOATS, type Body } from './body.ts';

/** The most ticks a frame runs, the rest of a long pause skipped. */
export const MAX_TICKS = 8;

/** What the body is to a point near it: how far, which way is out, and how its skin just moved. */
const Skin = d.struct({ near: d.f32, out: d.vec3f, moved: d.vec3f }).$name('Skin');

/** The body at a tick. */
const Stance = d
  .struct({ cones: d.arrayOf(Cone, CONES.length + 1), bones: d.arrayOf(Bone, BONES.length) })
  .$name('Stance');
const stance = tgpu.bindGroupLayout({
  stances: { storage: d.arrayOf(Stance), access: 'readonly' },
  /** The tick a step is in, and how far through it the step starts and ends. */
  moment: { uniform: d.vec4f },
});

const isArm = CONES.map(({ bone }) => /Arm|forearm/.test(bone));
/** The feet come last of the cones. */
const FEET = CONES.findIndex(({ bone }) => bone.startsWith('foot'));
const ARMS = { first: isArm.indexOf(true), last: isArm.lastIndexOf(true) };

/**
 * What a point at `at` feels of the body, its limbs `filled` to a share of their girth and its
 * arms not there at `armless` 1. A skirt's, at `slip` 1, rests on its slip too, and never hooks
 * over a foot.
 */
export const drift = (at: d.v3f, filled: number, armless: number, slip: number) => {
  'use gpu';
  const tick = d.u32(stance.$.moment.x);
  const start = stance.$.moment.y;
  const end = stance.$.moment.z;
  let sum = d.f32(0);
  let out = d.vec3f();
  let moved = d.vec3f();
  for (let i = d.u32(0); i <= CONES.length; i++) {
    const last = Cone(stance.$.stances[tick].cones[i]);
    const next = Cone(stance.$.stances[tick + 1].cones[i]);
    const a = std.mix(last.a, next.a, end);
    const b = std.mix(last.b, next.b, end);
    const way = b.xyz - a.xyz;
    const from = at - a.xyz;
    const t = std.saturate(std.dot(from, way) / std.dot(way, way));
    const off = from - way * t;
    const length = std.max(std.length(off), 1e-5);
    const arm = i >= ARMS.first && i <= ARMS.last;
    const near = length - std.mix(a.w, b.w, t) * filled + std.select(d.f32(0), armless, arm);
    if (i === CONES.length && slip < 0.5) continue;
    if (i >= FEET && i < CONES.length && slip > 0.5) continue;
    if (near > 0.09) continue;
    const weight = std.exp(-near * BLEND);
    const step = std.mix(next.a.xyz - last.a.xyz, next.b.xyz - last.b.xyz, t) * (end - start);
    sum += weight;
    out += off * (weight / length);
    moved += step * weight;
  }
  if (sum < 1e-6) return Skin({ near: 1, out: d.vec3f(0, 1, 0), moved: d.vec3f() });
  return Skin({
    near: -std.log(sum) / BLEND,
    out: std.normalize(out + d.vec3f(0, 1e-6, 0)),
    moved: moved / sum,
  });
};

/** Where a point of the fitting pose is on the body now, moving with up to four bones. */
export const worn = (at: d.v3f, of: d.v4u, weights: d.v4f) => {
  'use gpu';
  const tick = d.u32(stance.$.moment.x);
  let sum = d.vec3f();
  for (let k = d.u32(0); k < 4; k++) {
    if (weights[k] <= 0) continue;
    let blended = d.vec3f();
    for (let e = d.u32(0); e < 2; e++) {
      const bone = Bone(stance.$.stances[tick + e].bones[of[k]]);
      const from = at - bone.rest;
      const twice = std.cross(bone.turn.xyz, from) * 2;
      const placed = bone.at + from + twice * bone.turn.w + std.cross(bone.turn.xyz, twice);
      blended += placed * std.select(1 - stance.$.moment.z, stance.$.moment.z, e === 1);
    }
    sum += blended * weights[k];
  }
  return sum;
};

/** Cones and bones for each tick of a frame, blended between ticks for its `substeps` steps. */
export function createLimbs(root: TgpuRoot, substeps: number) {
  const ticks = MAX_TICKS + 1;
  const stances = root.createBuffer(d.arrayOf(Stance, ticks)).$usage('storage');
  const packed = new Float32Array(d.sizeOf(stances.dataType) / 4);
  const stride = packed.length / ticks;

  const moments = Array.from({ length: MAX_TICKS * substeps }, (_, i) =>
    root.createBindGroup(stance, {
      stances,
      moment: root.createUniform(
        d.vec4f,
        d.vec4f(
          Math.floor(i / substeps),
          (i % substeps) / substeps,
          ((i % substeps) + 1) / substeps,
          0,
        ),
      ),
    }),
  );

  // Made now, not at the first frame long enough to need them
  for (const moment of moments) root.unwrap(moment);

  return {
    substeps,

    /** Records the pose the body has at the end of tick `tick`, or before the first at -1. */
    write(body: Body, tick: number) {
      body.packCones(packed, (tick + 1) * stride);
      body.packBones(packed, (tick + 1) * stride + FLOATS.cones);
    },
    upload() {
      stances.write(packed.buffer);
    },
    /** Sets the step the kernels run next. */
    at(pass: TgpuComputePass, step: number) {
      pass.setBindGroup(moments[step]!);
    },
  };
}
export type Limbs = ReturnType<typeof createLimbs>;
