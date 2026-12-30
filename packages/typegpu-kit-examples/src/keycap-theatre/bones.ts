// A figure is a list of round cones, posed on the CPU each frame and read by `picture.ts`

import { d, type TgpuRoot } from 'typegpu';

export const MAX_BONES = 48;

export const Bone = d.struct({
  /** One end across the board, up it and out of it, in keys, and its radius. */
  head: d.vec4f,
  tail: d.vec4f,
  /** The matter it is made of. */
  matter: d.f32,
  /** How far it melts into the bones before it, in keys. */
  melt: d.f32,
  /** Added to its tone, such as for the legs on the far side. */
  tone: d.f32,
});

export type V3 = readonly [number, number, number];

/** Collects a figure's bones for one frame. */
export function createBones(root: TgpuRoot) {
  const buffer = root.createReadonly(d.arrayOf(Bone, MAX_BONES));
  const count = root.createUniform(d.u32);
  const list = Array.from({ length: MAX_BONES }, () => ({
    head: d.vec4f(),
    tail: d.vec4f(),
    matter: 0,
    melt: 0,
    tone: 0,
  }));
  let used = 0;

  return {
    buffer,
    count,

    clear() {
      used = 0;
    },

    add(from: V3, r0: number, to: V3, r1: number, matter: number, melt = 1, tone = 0) {
      const bone = list[used];
      if (!bone) return;
      used++;
      bone.head.x = from[0];
      bone.head.y = from[1];
      bone.head.z = from[2];
      bone.head.w = r0;
      bone.tail.x = to[0];
      bone.tail.y = to[1];
      bone.tail.z = to[2];
      bone.tail.w = r1;
      bone.matter = matter;
      bone.melt = melt;
      bone.tone = tone;
    },

    flush() {
      buffer.write(list);
      count.write(used);
    },
  };
}

export type Bones = ReturnType<typeof createBones>;
