// What a garment is on the GPU: its points, the threads between them and what it is told each frame

import { d, tgpu } from 'typegpu';

/** What a cloth is made of: how it hangs, folds and slides. */
export const Fabric = d
  .struct({
    /** Give of the threads, of the weave on the slant and of a fold, in metres a newton. */
    stretch: d.f32,
    shear: d.f32,
    fold: d.f32,
    /** Share of its speed across the cloth that the air takes, a second. */
    air: d.f32,
    /** Speed lost inside the cloth, a second. */
    damping: d.f32,
    friction: d.f32,
  })
  .$name('Fabric');

/** What a garment is told each frame. */
export const Orders = d
  .struct({
    /** The size's girth and length over the cut's. */
    size: d.vec2f,
    /** How firmly every point follows the body it was fitted on, and how firmly held ones do. */
    follow: d.f32,
    hold: d.f32,
    /** Where the fitting stands off the body while the garment comes or goes. */
    offset: d.vec3f,
    /** How far the body fills the garment: 0 for nobody at all. */
    filled: d.f32,
    /** The air's own speed. */
    wind: d.vec3f,
    /** How firmly the handful follows the pointer. */
    grip: d.f32,
    /** The pointer's ray, and how far along it the handful goes, or 0 for as far as it was taken. */
    eye: d.vec3f,
    reach: d.f32,
    along: d.vec3f,
    /** How far the wearer has pulled the handful back to `home`. */
    tug: d.f32,
    home: d.vec3f,
    /** How firmly the wearer's hands smooth what else hangs clear of them. */
    hands: d.f32,
  })
  .$name('Orders');

export const Rest = d
  .struct({
    /** Place in the fitting pose, and metres kept from the body. */
    worn: d.vec4f,
    weights: d.vec4f,
    bones: d.vec4u,
    around: d.vec4u,
    /** Metres to the nearest opening, and how firmly the point is held. */
    edge: d.vec2f,
    /** 1 for one worn under another layer, and 1 for one that hangs clear of the arms, 2 over a slip. */
    under: d.f32,
    clear: d.f32,
  })
  .$name('Rest');
/** A thread of `Pattern.threads`. */
export const Thread = d.struct({ a: d.u32, b: d.u32, length: d.f32, kind: d.u32 }).$name('Thread');
export const Taken = d
  .struct({ rank: d.atomic(d.u32), reach: d.f32, middle: d.vec3f })
  .$name('Taken');

export const cloth = tgpu.bindGroupLayout({
  points: { storage: d.arrayOf(d.vec4f), access: 'mutable' },
  rest: { storage: d.arrayOf(Rest), access: 'readonly' },
  orders: { uniform: Orders },
  fabric: { uniform: Fabric },
});
export const motion = tgpu.bindGroupLayout({
  before: { storage: d.arrayOf(d.vec4f), access: 'mutable' },
  speeds: { storage: d.arrayOf(d.vec4f), access: 'mutable' },
  normals: { storage: d.arrayOf(d.vec4f), access: 'mutable' },
});
export const weave = tgpu.bindGroupLayout({
  threads: { storage: d.arrayOf(Thread), access: 'readonly' },
  batch: { uniform: d.vec2u },
});
export const taking = tgpu.bindGroupLayout({
  taken: { storage: Taken, access: 'mutable' },
  /** Where each point of the handful was from its middle, and how firmly it is in hand. */
  grips: { storage: d.arrayOf(d.vec4f), access: 'mutable' },
});

/** Points a workgroup steps, and the bits that name a point. */
export const WORKGROUP = 64;
export const POINT_BITS = 15;
export const byPoint = tgpu.computeFn({
  workgroupSize: [WORKGROUP],
  in: { gid: d.builtin.globalInvocationId },
});
