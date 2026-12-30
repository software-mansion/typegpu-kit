import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { Body, HERE, swept, torque, turned, unturned, cornerOf, probeOf } from './bodies.ts';
import { GIVES, REACHES } from './floating.ts';
import { lipAt } from './ground.ts';
import type { Meetings } from './meetings.ts';
import type { Water } from './water.ts';
import { COUNT, LIP, PAGE, SPOUT, SYNC } from './week.ts';

/** How far below the lip a block may float and still scrape over it. */
const CLIMB = 0.22;
/** How far onto the lip the sync gets before it jams. */
const JAMS = 0.14;
/** Rounds of contact a tick, each half solved by the next. */
const ROUNDS = 3;
/** Points round a block that touch another: its corners and the middles of its sides. */
const PROBES = 8;

/** What a round of contacts does to a body. */
const Shove = d.struct({
  shift: d.vec2f,
  turn: d.f32,
  kick: d.vec2f,
  twist: d.f32,
  bump: d.f32,
  count: d.f32,
});

const Contact = d.struct({ normal: d.vec2f, deep: d.f32 });

/** How a corner sits inside a box: the way out of it. */
const inside = (local: d.v2f, half: d.v2f) => {
  'use gpu';
  const left = half - std.abs(local);
  const way = std.sign(local);
  if (left.x <= 0 || left.y <= 0) {
    return Contact({ normal: d.vec2f(), deep: 0 });
  }
  if (left.x < left.y) {
    return Contact({ normal: d.vec2f(way.x, 0), deep: left.x });
  }
  return Contact({ normal: d.vec2f(0, way.y), deep: left.y });
};

/** Keeps the meetings out of each other, inside the rim and behind the lip. */
export function createContacts(root: TgpuRoot, meetings: Meetings, water: Water) {
  const { bodies: body, plans, hand: held } = meetings;
  const shoves = root.createMutable(d.arrayOf(Shove, COUNT));

  /** Adds one touch at `offset` from a body, pushed along `normal`, to its shove. */
  const touch = (
    shove: d.ref<d.InferGPU<typeof Shove>>,
    offset: d.v2f,
    normal: d.v2f,
    deep: number,
    meeting: d.v2f,
    share: number,
    inertia: number,
  ) => {
    'use gpu';
    const lever = torque(offset, normal);
    const soft = share / (1 + (lever * lever) / inertia);
    shove.$.count += 1;
    shove.$.shift += normal * (deep * soft);
    shove.$.turn += (lever / inertia) * deep * soft;
    const closing = std.min(std.dot(meeting, normal), 0);
    const impulse = -closing * 1.3 * soft;
    shove.$.kick += normal * impulse;
    shove.$.twist += (lever / inertia) * impulse;
    shove.$.bump = std.max(shove.$.bump, -closing);
  };

  const collide = tgpu.computeFn({
    workgroupSize: [1],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const i = gid.x;
    if (i >= COUNT) {
      return;
    }
    const it = Body(body.$[i]);
    const plan = plans.$[i];
    let shove = Shove();
    if (it.life !== HERE || it.free === 0) {
      shoves.$[i] = Shove(shove);
      return;
    }
    const half = d.vec2f(plan.half);
    const inertia = std.dot(half, half) / 3;
    const mass = half.x * half.y * plan.draft;
    for (let j = d.u32(0); j < COUNT; j++) {
      const other = Body(body.$[j]);
      const theirs = plans.$[j];
      const apart = it.at - other.at;
      if (
        j === i ||
        other.life !== HERE ||
        std.length(apart.xz) > std.length(half) + std.length(theirs.half) ||
        std.abs(apart.y) > 0.5
      ) {
        continue;
      }
      const reach = d.vec2f(theirs.half);
      const heft = reach.x * reach.y * theirs.draft;
      const share = std.select(d.f32(1), heft / (heft + mass), other.free === 1);
      for (let k = 0; k < PROBES; k++) {
        const mine = turned(probeOf(k, half - 0.02), it.facing);
        const into = inside(unturned(mine + apart.xz, other.facing), reach);
        if (into.deep > 0) {
          const normal = turned(into.normal, other.facing);
          const relative =
            it.velocity.xz +
            swept(mine, it.spin) -
            other.velocity.xz -
            swept(mine + apart.xz, other.spin);
          touch(d.ref(shove), mine, normal, into.deep, relative, share, inertia);
        }
        const corner = turned(probeOf(k, reach - 0.02), other.facing);
        const from = corner - apart.xz;
        const out = inside(unturned(from, it.facing), half);
        if (out.deep > 0) {
          const normal = turned(out.normal, it.facing) * -1;
          const relative =
            it.velocity.xz + swept(from, it.spin) - other.velocity.xz - swept(corner, other.spin);
          touch(d.ref(shove), from, normal, out.deep, relative, share, inertia);
        }
      }
    }

    // The rim on three sides, and the lip in front unless it floats over it
    const open = water.weather.$.open;
    for (let k = 0; k < 4; k++) {
      const offset = turned(cornerOf(k, half), it.facing);
      const corner = it.at.xz + offset;
      const moving = it.velocity.xz + swept(offset, it.spin);
      const beside = std.abs(corner.x) - PAGE.width / 2;
      if (beside > 0) {
        const normal = d.vec2f(-std.sign(corner.x), 0);
        touch(d.ref(shove), offset, normal, beside, moving, 1, inertia);
      }
      const behind = -PAGE.depth / 2 - corner.y;
      if (behind > 0) {
        touch(d.ref(shove), offset, d.vec2f(0, 1), behind, moving, 1, inertia);
      }
      const over = corner.y - LIP.from;
      const stuck =
        i === SYNC && held.$ !== SYNC && open < GIVES && std.abs(it.at.x - SPOUT.x) < REACHES;
      if (
        over > std.select(d.f32(0), d.f32(JAMS), stuck) &&
        (stuck || it.at.y < lipAt(corner.x, open) - CLIMB)
      ) {
        const aside = std.abs(corner.x - SPOUT.x) - SPOUT.half;
        if (aside > 0 && aside < over && i !== SYNC) {
          const normal = d.vec2f(-std.sign(corner.x - SPOUT.x), 0);
          touch(d.ref(shove), offset, normal, aside, moving, 1, inertia);
        } else {
          const past = over - std.select(d.f32(0), d.f32(JAMS), stuck);
          touch(d.ref(shove), offset, d.vec2f(0, -1), past, moving, 1, inertia);
        }
      }
    }
    shoves.$[i] = Shove(shove);
  });

  const yieldTo = tgpu.computeFn({
    workgroupSize: [1],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const i = gid.x;
    if (i >= COUNT) {
      return;
    }
    const it = body.$[i];
    const shove = shoves.$[i];
    // Many touches share one push
    const share = 1 / std.max(1, shove.count * 0.5);
    const far = std.length(shove.shift) * share;
    const shift = shove.shift * share * (std.min(far, 0.05) / std.max(far, 1e-5)) * 0.6;
    it.at += d.vec3f(shift.x, 0, shift.y);
    it.yaw += std.clamp(shove.turn * share, -0.06, 0.06) * 0.6;
    it.velocity += d.vec3f(shove.kick.x, 0, shove.kick.y) * 0.7 * share;
    it.spin = std.clamp(it.spin + shove.twist * 0.7 * share, -6, 6);
    if (shove.bump > 0.35) {
      const knock = std.min(shove.bump, 3);
      it.squashing -= knock * 1.2;
      it.leaning += d.vec2f(shove.kick.y, -shove.kick.x) * 0.5;
    }
    it.facing = d.vec2f(std.cos(it.yaw), std.sin(it.yaw));
  });

  const colliding = root.createComputePipeline({ compute: collide });
  const yielding = root.createComputePipeline({ compute: yieldTo });
  /** Parts the meetings after a tick, in a compute pass. */
  return (pass: TgpuComputePass) => {
    for (let k = 0; k < ROUNDS; k++) {
      colliding.with(pass).dispatchWorkgroups(COUNT);
      yielding.with(pass).dispatchWorkgroups(COUNT);
    }
  };
}
