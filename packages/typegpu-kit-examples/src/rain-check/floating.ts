import { randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { Body, FALLING, GONE, HERE, swept, torque, turned, unturned, cornerOf } from './bodies.ts';
import { floorAt, groundAt } from './ground.ts';
import type { Meetings } from './meetings.ts';
import { TICK } from './cells.ts';
import type { Water } from './water.ts';
import { COUNT, DUCK, LIP, PAGE, SPOUT, SYNC } from './week.ts';

/** Weight of a floating block against its buoyancy, and its fall through air. */
const HEAVE = 9;
const FALL = 11;
/** Out of every picture, a tall one's too. */
const LOWEST = -11;
/** How far a block leans before it is over the edge. */
const STEEPEST = 0.24;
/** How fast the water over the lip takes along what lies on it, and lifts it there. */
const WEIR = { speed: 0.9, lift: 0.012 };
/** How fast water carries a block along, and drags it round. */
const CARRY = 3.4;
const TWIST = 5;
/** Points around a block that feel the water, just outside its sides. */
const FEELERS = 16;
const MARGIN = 0.045;
/** A block springs back into shape this stiffly, losing this much. */
const JELLY = { stiffness: 260, damping: 9 };
/** Where the stand-up comes back up. */
const SURFACES = { x: 1.25, z: 0.1 };
/** How next week lands: from how high, and how fast. */
const LANDING = { height: 3.4, speed: 5 };
/** How the sync leaves the spout when it can hold no more. */
const CORK = { up: 4.8, out: 2.6, aside: 0.5, spin: 1.3 };
/** How far the lip sinks to let the sync go. */
const GIVES = 0.35;
/** How far beside the spout the sync still jams in it. */
const REACHES = 1.15;

const Felt = d.struct({ level: d.f32, slope: d.vec2f, along: d.vec2f, twist: d.f32, wet: d.f32 });

/** The highest ground under a body: the page, or the lip it slides over. */
const underneath = (it: d.InferGPU<typeof Body>, half: d.v2f, open: number) => {
  'use gpu';
  let high = floorAt(it.at.xz);
  for (let k = 0; k < 4; k++) {
    const corner = it.at.xz + turned(cornerOf(k, half * 0.9), it.facing);
    if (corner.y < PAGE.depth / 2 && std.abs(corner.x) < PAGE.width / 2) {
      // Lines and hollows don't lower a block that spans them
      high = std.max(high, groundAt(corner, open));
    }
  }
  return high;
};

/** Moves the meetings through the water: it lifts, carries, turns and leans them. */
export function createFloating(root: TgpuRoot, meetings: Meetings, water: Water) {
  const { bodies: body, plans, orders, hand: held, cue: cued, comeback: quacks } = meetings;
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

  const settleLeave = (i: number) => {
    'use gpu';
    const it = body.$[i];
    it.squash += it.squashing * TICK;
    it.squashing += (-it.squash * JELLY.stiffness - it.squashing * JELLY.damping) * TICK;
    it.squash = std.clamp(it.squash, -0.35, 0.35);
    it.facing = d.vec2f(std.cos(it.yaw), std.sin(it.yaw));
  };

  /** The water around a body, from points just outside its sides. */
  const feel = (i: number) => {
    'use gpu';
    const it = Body(body.$[i]);
    const half = plans.$[i].half + MARGIN;
    let count = d.f32(0);
    let wet = d.f32(0);
    let sum = d.f32(0);
    let middle = d.vec2f();
    let rise = d.vec2f();
    let spread = d.vec2f(1e-4);
    let along = d.vec2f();
    let twist = d.f32(0);
    let weight = d.f32(1e-4);
    for (let k = 0; k < FEELERS; k++) {
      // Around the rectangle, four a side
      const side = k >> 2;
      const t = (d.f32(k & 3) + 0.5) / 2 - 1;
      const sign = d.f32(side & 1) * 2 - 1;
      const local = std.select(d.vec2f(t, sign), d.vec2f(sign, t), side < 2) * half;
      const offset = turned(local, it.facing);
      const at = it.at.xz + offset;
      if (std.abs(at.x) > PAGE.width / 2 || std.abs(at.y) > PAGE.depth / 2) {
        continue;
      }
      const here = water.read(at);
      if (here.raised > 0.12 || here.pressed > 0.02) {
        continue;
      }
      count += 1;
      sum += here.level;
      rise += offset * here.level;
      spread += offset * offset;
      middle += offset;
      const deep = std.saturate(here.depth / 0.09);
      wet += std.step(0.012, here.depth);
      const relative = here.velocity - it.velocity.xz - swept(offset, it.spin);
      along += here.velocity * deep;
      twist += torque(offset, relative) * deep;
      weight += deep;
    }
    // Hemmed in, it feels the water under it
    const under = water.read(it.at.xz);
    const hemmed = std.saturate(1 - count / 4) * it.afloat * std.step(0.02, under.pressed);
    const known = std.max(count, 1);
    const around = std.select(sum / known, floorAt(it.at.xz), count < 0.5);
    return Felt({
      level: std.mix(around, std.select(it.at.y, under.level, under.depth > 0.01), hemmed),
      slope: std.clamp(
        (rise - (middle * sum) / known) /
          std.max(spread - (middle * middle) / known, d.vec2f(0.02)),
        d.vec2f(-0.8),
        d.vec2f(0.8),
      ),
      along: along / weight,
      twist: twist / weight / std.max(std.dot(half, half), 0.05),
      wet: wet / known,
    });
  };

  const move = tgpu.computeFn({
    workgroupSize: [1],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const i = gid.x;
    const it = body.$[i];
    const plan = plans.$[i];
    const order = orders.$;
    const cue = cued.$;
    const me = d.i32(i);
    const open = water.weather.$.open;
    randf.seed2(d.vec2f(d.f32(i) + 0.3, 1.7));
    const chance = d.vec3f(randf.sample(), randf.sample(), randf.sample()) * 2 - 1;

    if (cue === 1) {
      it.wait = plan.wait;
    }
    if (it.wait > 0) {
      it.wait -= TICK;
      it.scale = std.min(it.scale, std.saturate((it.wait - 0.08) / 0.25));
      if (it.wait <= 0) {
        it.at = d.vec3f(plan.home.x, LANDING.height, plan.home.y);
        it.velocity = d.vec3f(0, -LANDING.speed, 0);
        it.yaw = 0;
        it.spin = 0;
        it.lean = chance.xy * 0.12;
        it.leaning = d.vec2f();
        it.afloat = 0;
        it.free = 0;
        it.sunk = 0;
        it.scale = 1;
        it.life = HERE;
        it.wait = -1;
        if (i === DUCK) {
          quacks.$ = 0;
        }
      }
    }
    if (cue === 2 && i === DUCK) {
      // Up from the bottom of the lake, like a bath toy let go
      quacks.$ = 1;
      it.at = d.vec3f(SURFACES.x, -0.3, SURFACES.z);
      it.velocity = d.vec3f(0, 4.4, 0);
      it.yaw = -0.35;
      it.spin = 0.9;
      it.lean = d.vec2f(0.24, 0.1);
      it.leaning = d.vec2f();
      it.life = HERE;
      it.afloat = 1;
      it.free = 1;
      it.sunk = 0;
      it.scale = 0.4;
      it.squashing = 4;
    }
    if (cue === 3 && i === DUCK && it.life === HERE) {
      it.life = FALLING;
      it.velocity = d.vec3f(0, -0.6, 0);
    }
    if (cue === 4 && it.stuck === 1 && it.at.z + plan.half.y > LIP.from - 0.04) {
      it.life = FALLING;
      it.velocity = d.vec3f(CORK.aside, CORK.up, CORK.out);
      it.spin = CORK.spin;
      it.leaning = d.vec2f(-2.4, 0.6);
      it.squashing = 7;
    }
    if (it.wait <= 0) {
      it.scale = std.min(it.scale + TICK * 5, 1);
    }

    if (it.life === FALLING) {
      it.velocity.y -= FALL * TICK;
      it.leaning.x += 5 * TICK;
      it.at += it.velocity * TICK;
      it.lean += it.leaning * TICK;
      it.yaw += it.spin * TICK;
      if (it.at.y < LOWEST) {
        it.life = GONE;
      }
      settleLeave(i);
      return;
    }
    if (it.life === GONE) {
      return;
    }

    const felt = feel(i);
    const draft = std.clamp(plan.draft * order.weight, 0.06, plan.height * 0.8);
    const under = underneath(Body(it), plan.half, open);
    const inHand = held.$ === me;
    const jams = i === SYNC && !inHand && open < GIVES && std.abs(it.at.x - SPOUT.x) < REACHES;
    it.stuck = std.select(d.u32(0), d.u32(1), jams);

    // Stuck to the page until the water is deep enough around it, then it comes loose at once
    if (it.free === 0) {
      if (inHand || (felt.level - it.at.y > draft * 1.12 && felt.wet > 0.7 && it.at.y < 0.2)) {
        it.free = 1;
        // The lighter it is, the more it bobs up
        it.velocity.y += 0.3 + 0.2 / plan.draft;
        it.leaning += chance.xy * 1.6;
        it.spin += (std.sign(chance.z) * 0.1) / plan.draft;
        it.squashing += 3;
      }
    } else if (
      !inHand &&
      felt.level - under < draft * 0.35 &&
      it.at.y < under + 0.02 &&
      // Not on the lip, where the water still has it
      under < floorAt(it.at.xz) + 0.08
    ) {
      it.free = 0;
    }
    const goal = d.f32(it.free);
    it.afloat += std.clamp(goal - it.afloat, -TICK * 2.5, TICK * 4.5);

    const deep = felt.level - it.at.y;
    it.sunk += (std.clamp(deep, 0, plan.height * 0.95) - it.sunk) * 0.35;

    if (inHand) {
      const lift = std.max(felt.level, under) + 0.32;
      const pull = d.vec3f(order.reach.x, lift, order.reach.y) - it.at;
      it.velocity += (pull * 110 - it.velocity * 15) * TICK;
      const flying = std.length(it.velocity.xz);
      it.velocity = d.vec3f(
        it.velocity.xz * std.min(1, 7 / std.max(flying, 0.01)),
        it.velocity.y,
      ).xzy;
      it.spin -= it.spin * 4 * TICK;
      const swing = d.vec2f(it.velocity.z, -it.velocity.x) * -0.06;
      it.leaning += ((swing - it.lean) * 60 - it.leaning * 9) * TICK;
    } else {
      const heave = std.clamp(deep / draft - 1, -FALL / HEAVE, 2.4) * HEAVE;
      const falls = std.mix(-FALL, heave, d.f32(it.free));
      // Water running under one on the lip still takes it along
      const slides = std.step(LIP.from + 0.02, it.at.z + plan.half.y) * felt.wet;
      const wetness = std.max(std.saturate(deep / 0.1), slides) * d.f32(it.free);
      it.velocity.y += (falls - it.velocity.y * 3.2 * wetness) * TICK;
      const along = std.max(felt.along, d.vec2f(-99, slides * WEIR.speed - (1 - slides) * 99));
      const carried = (along - it.velocity.xz) * CARRY - felt.slope * 5;
      it.velocity.x += carried.x * wetness * TICK;
      it.velocity.z += carried.y * wetness * TICK;
      it.spin += (felt.twist * TWIST - it.spin * 0.5) * wetness * TICK;
      let level = d.vec2f(-felt.slope.y, felt.slope.x) * 0.9 * wetness;
      if (jams && it.at.z + plan.half.y > LIP.from - 0.04) {
        // Run aground on the lip, its nose in the air, it shakes with what squirts past it
        const time = water.weather.$.seconds;
        level += d.vec2f(std.sin(time * 9) * 0.045 - 0.1, std.sin(time * 6.3) * 0.03);
        // and the draw of the spout keeps it there
        it.velocity.x += (SPOUT.x - it.at.x) * 4 * TICK;
      }
      it.leaning += ((level - it.lean) * 70 - it.leaning * 4) * TICK;
    }
    const speed = std.length(it.velocity.xz);
    const most = std.min(1, 5 / std.max(speed, 0.01));
    it.velocity.x *= most;
    it.velocity.z *= most;

    it.at += it.velocity * TICK;
    it.yaw += it.spin * TICK;
    it.lean += it.leaning * TICK;
    const tipped = std.length(it.lean);
    if (tipped > STEEPEST) {
      it.lean *= STEEPEST / tipped;
      it.leaning *= 0.6;
    }

    if (it.at.y <= under) {
      if (it.velocity.y < -1.2) {
        it.squashing += it.velocity.y * 1.1;
        it.leaning += chance.yx * 0.8;
      }
      const lifted = std.select(
        std.max(it.at.y, under - 0.02) + 0.02,
        it.at.y + WEIR.lift,
        it.free === 1,
      );
      it.at.y = std.min(lifted, under);
      it.velocity.y = std.max(-it.velocity.y * 0.18, 0);
      const rubs = std.exp(-TICK * std.mix(5, 0.8, felt.wet * d.f32(it.free)));
      it.velocity.x *= rubs;
      it.velocity.z *= rubs;
      it.spin *= rubs;
    }
    if (it.free === 0) {
      // Standing, it settles back level
      it.velocity = d.vec3f(0, it.velocity.y, 0);
      it.spin = 0;
    }

    if (it.at.z > PAGE.depth / 2 - 0.08) {
      it.life = FALLING;
      it.velocity.z = std.max(it.velocity.z, 0.9);
    }
    settleLeave(i);
  });

  const picking = root.createComputePipeline({ compute: pick });
  const moving = root.createComputePipeline({ compute: move });
  return {
    /** Hears the orders of a tick, before the water steps. */
    listen(pass: TgpuComputePass) {
      picking.with(pass).dispatchWorkgroups(1);
    },
    /** Moves every meeting one tick. */
    step(pass: TgpuComputePass) {
      moving.with(pass).dispatchWorkgroups(COUNT);
    },
  };
}
