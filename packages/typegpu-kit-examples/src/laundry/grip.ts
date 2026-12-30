// Takes hold of the cloth: the particle nearest the ray a hand reaches along

import { d, std, tgpu, type TgpuComputePass, type TgpuReadonly, type TgpuRoot } from 'typegpu';
import { Hand, Thread } from './records.ts';
import { NONE } from './tailor.ts';

const WORKGROUP = 64;

export function createGrip(
  root: TgpuRoot,
  options: {
    count: number;
    points: { readonly $: d.v4f[] };
    threads: TgpuReadonly<d.WgslArray<typeof Thread>>;
  },
) {
  const { count, points, threads } = options;
  // The kernel packs a distance above a particle's index, 16 bits each
  if (count > 0xffff)
    throw new Error(`laundry: ${count} particles, more than a hand can tell apart`);
  const hand = root.createUniform(Hand);
  const nearest = root.createMutable(d.atomic(d.u32), NONE);
  const held = root.createMutable(d.vec4f);

  const reach = tgpu.computeFn({
    workgroupSize: [WORKGROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= count) {
      return;
    }
    if (threads.$[gid.x]!.piece !== hand.$.piece) {
      return;
    }
    const from = points.$[gid.x]!.xyz - hand.$.eye;
    const along = std.dot(from, hand.$.toward);
    const off = std.length(from - hand.$.toward * along);
    const key = d.u32(std.min(off * 4000, 65534)) << 16;
    std.atomicMin(nearest.$, key | gid.x);
  });

  const grasp = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    const slot = std.atomicLoad(nearest.$) & 0xffff;
    if (slot < count) {
      held.$ = d.vec4f(threads.$[slot]!.uv, 0, 0);
    }
    std.atomicStore(nearest.$, NONE);
  });
  const reaching = root.createComputePipeline({ compute: reach });
  const grasping = root.createComputePipeline({ compute: grasp });

  return {
    hand,
    /** Where on its piece the hand holds, in x and y. */
    held,
    /** Takes the particle nearest the hand's ray. */
    grasp(pass: TgpuComputePass) {
      reaching.with(pass).dispatchWorkgroups(Math.ceil(count / WORKGROUP));
      grasping.with(pass).dispatchWorkgroups(1);
    },
  };
}
