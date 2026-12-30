import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import type { Cloth } from './cloth.ts';
import type { Layout } from './layout.ts';

/** Takes hold of the particle under the finger, seen from the eye. */
export function createGrip(root: TgpuRoot, cloth: Cloth) {
  const { plan, rig } = cloth;
  const state = cloth.live.as('mutable');
  const nearest = root.createMutable(d.atomic(d.u32), 0xffffffff);
  const eye = root.createUniform(d.vec4f);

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
    const apart = std.length(off - ray * along) / plan.$.spacing + along * 0.8;
    const rank = d.u32(std.clamp(apart * 90, 0, 65_535));
    std.atomicMin(nearest.$, (rank << 16) | (gid.y * plan.$.size.x + gid.x));
  });
  const take = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    const found = std.atomicLoad(nearest.$) & 0xffff;
    state.$.grip = d.vec2f(d.f32(found % plan.$.size.x), d.f32(std.intdiv(found, plan.$.size.x)));
    std.atomicStore(nearest.$, 0xffffffff);
  });
  const seeking = root.createComputePipeline({ compute: seek });
  const taking = root.createComputePipeline({ compute: take });

  let reaching = false;
  return {
    /** Takes hold of the cloth under the finger at `rig.handFrom`, seen from `from`, when next recorded. */
    grab(from: ArrayLike<number>) {
      eye.write(d.vec4f(from[0]!, from[1]!, from[2]!, 0));
      reaching = true;
    },
    /** Finds what the finger took hold of, once after each `grab`, before the cloth's steps. */
    record(pass: TgpuComputePass, { size }: Layout) {
      if (!reaching) return;
      reaching = false;
      seeking.with(pass).dispatchWorkgroups(Math.ceil(size.x / 8), Math.ceil(size.y / 8));
      taking.with(pass).dispatchWorkgroups(1);
    },
  };
}
export type Grip = ReturnType<typeof createGrip>;
