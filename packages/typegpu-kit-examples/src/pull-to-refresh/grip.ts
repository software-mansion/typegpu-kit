import { readback, type Frame, type Scope } from '@typegpu/kit';
import { d, std, tgpu, type TgpuComputePass } from 'typegpu';
import type { Cloth } from './cloth.ts';
import type { Layout } from './layout.ts';

/** Particles away from the finger that it still takes hold of, and how finely that is measured. */
const REACH = 12;
const FINE = 90;

/** Takes hold of the particle under the finger, seen from the eye. */
export function createGrip(root: Scope, cloth: Cloth) {
  const { plan, rig } = cloth;
  const state = cloth.live.as('mutable');
  const nearest = root.createMutable(d.atomic(d.u32), 0xffffffff);
  const eye = root.createUniform(d.vec4f);
  /** 1 once the finger has come down on the bare wall. */
  const missed = root.createMutable(d.u32);
  const probe = readback.create(root, missed.buffer, { decode: (value) => value === 1 });

  const seek = tgpu.computeFn({
    workgroupSize: [8, 8],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= plan.$.size.x || gid.y >= plan.$.size.y) {
      return;
    }
    if (cloth.woundAt(gid.y, rig.$.fedFrom) > 0) {
      return;
    }
    const off = cloth.at(gid.x, gid.y) - eye.$.xyz;
    const ray = std.normalize(rig.$.handFrom - eye.$.xyz);
    const along = std.dot(off, ray);
    // A little depth decides between two layers under the finger
    const apart = std.length(off - ray * along) / plan.$.spacing;
    const nearer = (along - std.length(eye.$.xyz)) * 0.8 + 1;
    const rank = d.u32(std.clamp((apart + nearer) * FINE, 0, 65_535));
    std.atomicMin(nearest.$, (rank << 16) | (gid.y * plan.$.size.x + gid.x));
  });
  const take = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    const best = std.atomicLoad(nearest.$);
    std.atomicStore(nearest.$, 0xffffffff);
    // On the bare wall there is nothing to hold, which is far off the page
    missed.$ = d.u32(0);
    if (best >>> 16 > (REACH + 1) * FINE) {
      missed.$ = 1;
      state.$.grip = d.vec2f(-1e4);
      return;
    }
    const found = best & 0xffff;
    state.$.grip = d.vec2f(d.f32(found % plan.$.size.x), d.f32(std.intdiv(found, plan.$.size.x)));
  });
  const seeking = root.createComputePipeline({ compute: seek });
  const taking = root.createComputePipeline({ compute: take });

  let reaching = false;
  return {
    /** Takes hold of the cloth under the finger at `rig.handFrom`, seen from `from`, when next prepared. */
    grab(from: ArrayLike<number>) {
      eye.write(d.vec4f(from[0]!, from[1]!, from[2]!, 0));
      reaching = true;
      probe.reset();
    },
    /** Finds what the finger took hold of, once after each `grab`, before the cloth's steps. */
    prepare(pass: TgpuComputePass, { size }: Layout) {
      if (!reaching) return;
      reaching = false;
      seeking.with(pass).dispatchWorkgroups(Math.ceil(size.x / 8), Math.ceil(size.y / 8));
      taking.with(pass).dispatchWorkgroups(1);
      probe.request();
    },
    /** Copies what came of the last `grab`, after the pass it was prepared in. */
    capture(frame: Frame) {
      probe.capture(frame);
    },
    /** Says once, a few frames after a `grab`, that it took hold of nothing. */
    slipped: () => probe.take() === true,
  };
}
export type Grip = ReturnType<typeof createGrip>;
