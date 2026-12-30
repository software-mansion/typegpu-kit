import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { HERE, unturned } from './bodies.ts';
import type { Meetings } from './meetings.ts';
import { COUNT } from './week.ts';

/** Hears the hand and the story, each order once: finds the meeting under the pointer, too. */
export function createListener(root: TgpuRoot, meetings: Meetings) {
  const { bodies: body, plans, orders, hand: held, cue: cued } = meetings;
  /** The beat of the last orders heard. */
  const heard = root.createMutable(d.u32, 0xffffffff);
  /** Picks the meeting under the pointer's ray. */
  const pick = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    const order = orders.$;
    if (order.holding < 0.5) {
      held.$ = -1;
    }
    // An order counts in the first tick it is given in
    const fresh = heard.$ !== order.beat;
    heard.$ = order.beat;
    cued.$ = std.select(d.u32(0), order.cue, fresh);
    if (order.grab === 0 || !fresh) {
      return;
    }
    let nearest = d.f32(1e6);
    let found = d.i32(-1);
    for (let i = 0; i < COUNT; i++) {
      const it = body.$[i];
      if (it.life !== HERE) {
        continue;
      }
      const from = order.origin - it.at;
      const o = unturned(from.xz, it.facing);
      const v = unturned(order.direction.xz, it.facing);
      const plan = plans.$[i];
      const high = d.vec3f(plan.half.x, plan.height, plan.half.y);
      const low = d.vec3f(-plan.half.x, 0, -plan.half.y);
      const origin = d.vec3f(o.x, from.y, o.y);
      const inverse = 1 / (d.vec3f(v.x, order.direction.y, v.y) + 1e-6);
      const a = (low - origin) * inverse;
      const b = (high - origin) * inverse;
      const near = std.min(a, b);
      const far = std.max(a, b);
      const enter = std.max(near.x, near.y, near.z);
      if (enter < std.min(far.x, far.y, far.z) && enter < nearest) {
        nearest = enter;
        found = i;
      }
    }
    if (found < 0) {
      return;
    }
    if (order.grab === 1) {
      held.$ = found;
    } else {
      // A tap dunks it, or squashes one that stands
      const it = body.$[found];
      it.velocity.y = std.mix(it.velocity.y, -3.2, it.afloat);
      it.squashing = -5;
      it.leaning = std.mix(it.leaning, d.vec2f(1.6, -1.1), it.afloat);
    }
  });

  const picking = root.createComputePipeline({ compute: pick });
  /** Hears the orders of a tick, in a compute pass, before the water steps. */
  return (pass: TgpuComputePass) => {
    picking.with(pass).dispatchWorkgroups(1);
  };
}
