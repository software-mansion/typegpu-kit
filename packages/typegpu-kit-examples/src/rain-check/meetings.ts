import * as sdf from '@typegpu/sdf';
import { randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { floorAt, groundAt, lipAt } from './ground.ts';
import { TICK, type Water } from './water.ts';
import { CELL, COUNT, DUCK, GRID, LIP, MEETINGS, PAGE, slotOf, SPOUT, SYNC } from './week.ts';

/** Where a meeting is in its life: in the week, over the edge, or gone. */
export const HERE = 0;
const FALLING = 1;
export const GONE = 2;

/** Corner radius of a block's footprint. */
export const CORNER = 0.1;
/** Weight of a floating block against its buoyancy, and its fall through air. */
const HEAVE = 9;
const FALL = 11;
/** How far a block leans before it is over the edge. */
const STEEPEST = 0.24;
/** How far below the lip a block may float and still scrape over it. */
const CLIMB = 0.22;
/** How fast the water over the lip takes along what lies on it, and lifts it there. */
const WEIR = { speed: 0.9, lift: 0.012 };
/** How far inside its sides a block hides the water, clear of its waterline. */
const HIDES = 0.05;
/** How fast water carries a block along, and drags it round. */
const CARRY = 3.4;
const TWIST = 5;
/** Points around a block that feel the water, just outside its sides. */
const FEELERS = 16;
const MARGIN = 0.045;
/** A block springs back into shape this stiffly, losing this much. */
const JELLY = { stiffness: 260, damping: 9 };
/** The order next week lands in: the stand-up alone, a beat, then everything. */
const LANDING = { height: 3.4, speed: 5, pause: 0.55, stagger: 0.07 };

export const Body = d.struct({
  /** The middle of its underside. */
  at: d.vec3f,
  yaw: d.f32,
  velocity: d.vec3f,
  spin: d.f32,
  /** Lean about x and z, as an angle around each, and how fast it leans. */
  lean: d.vec2f,
  leaning: d.vec2f,
  /** Cosine and sine of the yaw. */
  facing: d.vec2f,
  /** From 0 standing on the page, where it is terrain, to 1 free in the water. */
  afloat: d.f32,
  /** How deep it sits in the water, the head it presses down with. */
  sunk: d.f32,
  squash: d.f32,
  squashing: d.f32,
  scale: d.f32,
  /** Seconds until it is put back in its slot, or below 0. */
  wait: d.f32,
  life: d.u32,
  /** 1 while it wants to float, 0 while it stands. */
  free: d.u32,
});

const Plan = d.struct({ home: d.vec2f, half: d.vec2f, height: d.f32, draft: d.f32, wait: d.f32 });

/** What the hand and the story do to the meetings, written once a frame. */
export const Orders = d.struct({
  /** The pointer's ray. */
  origin: d.vec3f,
  /** Above 0 while the pointer is down. */
  holding: d.f32,
  direction: d.vec3f,
  /** Scales every draft: how much weight meetings carry. */
  weight: d.f32,
  /** Where the hand holds a meeting. */
  reach: d.vec2f,
  /** 1 in the tick a stroke begins, 2 in the tick of a tap. */
  grab: d.u32,
  /** 1 in the tick next week is booked, 2 in the tick the duck comes back. */
  cue: d.u32,
});

const Shove = d.struct({ shift: d.vec2f, turn: d.f32, kick: d.vec2f, twist: d.f32, bump: d.f32 });

/** `v` turned by a yaw whose cosine and sine are `facing`, from a body's space to the page's. */
const turned = (v: d.v2f, facing: d.v2f) => {
  'use gpu';
  return d.vec2f(v.x * facing.x + v.y * facing.y, v.y * facing.x - v.x * facing.y);
};

const unturned = (v: d.v2f, facing: d.v2f) => {
  'use gpu';
  return d.vec2f(v.x * facing.x - v.y * facing.y, v.y * facing.x + v.x * facing.y);
};

/** The velocity a spin gives at an offset. Yaw turns z towards x. */
const swept = (offset: d.v2f, spin: number) => {
  'use gpu';
  return d.vec2f(offset.y, -offset.x) * spin;
};

const torque = (offset: d.v2f, force: d.v2f) => {
  'use gpu';
  return offset.y * force.x - offset.x * force.y;
};

const cornerOf = (k: number, half: d.v2f) => {
  'use gpu';
  return half * d.vec2f(d.f32(k & 1) * 2 - 1, d.f32(k >> 1) * 2 - 1);
};

/** Bodies of the meetings, which the water lifts, carries and turns. */
export function createMeetings(root: TgpuRoot) {
  const plans = root.createReadonly(
    d.arrayOf(Plan, COUNT),
    MEETINGS.map((meeting, i) => {
      const { x, z, halfX, halfZ } = slotOf(meeting);
      const { height, draft } = meeting;
      const rank = i === DUCK ? 0 : LANDING.pause + ((i * 7) % COUNT) * LANDING.stagger;
      return {
        home: d.vec2f(x, z),
        half: d.vec2f(halfX, halfZ),
        height,
        draft,
        wait: rank + 0.35,
      };
    }),
  );
  const placed = () =>
    MEETINGS.map((meeting) => {
      const { x, z } = slotOf(meeting);
      return {
        at: d.vec3f(x, 0, z),
        yaw: 0,
        velocity: d.vec3f(),
        spin: 0,
        lean: d.vec2f(),
        leaning: d.vec2f(),
        facing: d.vec2f(1, 0),
        afloat: 0,
        sunk: 0,
        squash: 0,
        squashing: 0,
        scale: 1,
        wait: -1,
        life: HERE,
        free: 0,
      };
    });
  const bodies = root.createBuffer(d.arrayOf(Body, COUNT), placed()).$usage('storage');
  const body = bodies.as('mutable');
  const seen = bodies.as('readonly');
  const shoves = root.createMutable(d.arrayOf(Shove, COUNT));
  const orders = root.createUniform(Orders);
  /** The meeting in the hand, or -1. */
  const held = root.createMutable(d.i32, -1);
  /** 1 once the stand-up has come back as a duck. */
  const quacks = root.createMutable(d.f32, 0);

  /** What the meetings do to the water at a point: raise its bed, or press on it. */
  const standing = (at: d.v2f) => {
    'use gpu';
    let raised = d.f32(0);
    let pressed = d.f32(0);
    let hidden = d.f32(99);
    for (let i = 0; i < COUNT; i++) {
      const it = seen.$[i];
      const plan = plans.$[i];
      const away = at - it.at.xz;
      if (it.life !== HERE || std.dot(away, away) > std.dot(plan.half, plan.half) + 0.05) {
        continue;
      }
      const edge = sdf.sdRoundedBox2d(unturned(away, it.facing), plan.half * it.scale, CORNER);
      const cover = std.saturate(0.5 - edge / (CELL * 3));
      raised = std.max(raised, cover * (1 - it.afloat) * plan.height * it.scale);
      pressed = std.max(pressed, cover * it.afloat * it.sunk);
      if (edge < -HIDES && it.afloat > 0.5 && it.sunk < plan.height * 0.9) {
        hidden = std.min(hidden, it.at.y + 0.04);
      }
    }
    // The big one plugs the spout when it jams there
    if (at.y > LIP.from - 0.06 && std.abs(at.x - SPOUT.x) < SPOUT.half + 0.12) {
      const plug = seen.$[SYNC];
      const near =
        std.smoothstep(1.2, 0.95, LIP.from - plug.at.z) *
        std.smoothstep(0.75, 0.35, std.abs(plug.at.x - SPOUT.x)) *
        std.smoothstep(0.35, 0.2, plug.at.y);
      const seals = std.select(d.f32(0), near, plug.life === HERE);
      raised = std.max(raised, seals * (LIP.height - SPOUT.height));
    }
    return d.vec3f(raised, pressed, hidden);
  };

  /** Picks the meeting under the pointer's ray. */
  const pick = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    const order = orders.$;
    if (order.holding < 0.5) {
      held.$ = -1;
    }
    if (order.grab === 0) {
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

  const settleLeave = (i: number) => {
    'use gpu';
    const it = body.$[i];
    it.squash += it.squashing * TICK;
    it.squashing += (-it.squash * JELLY.stiffness - it.squashing * JELLY.damping) * TICK;
    it.squash = std.clamp(it.squash, -0.35, 0.35);
    it.facing = d.vec2f(std.cos(it.yaw), std.sin(it.yaw));
  };

  const create = (water: Water) => {
    /** The water around a body, from points just outside its sides. */
    const feel = (i: number) => {
      'use gpu';
      const it = Body(body.$[i]);
      const half = plans.$[i].half + MARGIN;
      let count = d.f32(0);
      let wet = d.f32(0);
      let sum = d.f32(0);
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
        slope: std.clamp(rise / spread, d.vec2f(-0.8), d.vec2f(0.8)),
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
      if (i >= COUNT) {
        return;
      }
      const it = body.$[i];
      const plan = plans.$[i];
      const order = orders.$;
      const me = d.i32(i);
      const open = water.weather.$.open;
      randf.seed2(d.vec2f(d.f32(i) + 0.3, 1.7));
      const chance = d.vec3f(randf.sample(), randf.sample(), randf.sample()) * 2 - 1;

      if (order.cue === 1) {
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
      if (order.cue === 2 && i === DUCK) {
        quacks.$ = 1;
        if (it.life === HERE) {
          it.velocity.y = 2.4;
        } else {
          it.at = d.vec3f(-1.1, -0.35, 0.75);
          it.velocity = d.vec3f(0.1, 4.6, 0);
          it.yaw = 0.5;
          it.spin = 1.2;
          it.lean = d.vec2f(0.3, 0.1);
          it.leaning = d.vec2f();
          it.life = HERE;
          it.afloat = 1;
          it.free = 1;
          it.scale = 0.3;
        }
        it.squashing = 4;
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
        if (it.at.y < -7) {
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

      // Stuck to the page until the water is deep enough around it, then it comes loose at once
      if (it.free === 0) {
        if (inHand || (felt.level - it.at.y > draft * 1.12 && felt.wet > 0.7 && it.at.y < 0.2)) {
          it.free = 1;
          it.velocity.y += 0.75;
          it.leaning += chance.xy * 1.6;
          it.spin += chance.z * 0.5;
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
        const lift = std.max(felt.level, under) + 0.22;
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
        const level = d.vec2f(-felt.slope.y, felt.slope.x) * 0.9 * wetness;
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
        for (let k = 0; k < 4; k++) {
          const mine = turned(cornerOf(k, half - 0.02), it.facing);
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
          const corner = turned(cornerOf(k, reach - 0.02), other.facing);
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
        const stuck = i === SYNC && held.$ !== SYNC;
        if (over > 0 && (stuck || it.at.y < lipAt(corner.x, open) - CLIMB)) {
          const aside = std.abs(corner.x - SPOUT.x) - SPOUT.half;
          if (aside > 0 && aside < over && i !== SYNC) {
            const normal = d.vec2f(-std.sign(corner.x - SPOUT.x), 0);
            touch(d.ref(shove), offset, normal, aside, moving, 1, inertia);
          } else {
            touch(d.ref(shove), offset, d.vec2f(0, -1), over, moving, 1, inertia);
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
      const far = std.length(shove.shift);
      const shift = shove.shift * (std.min(far, 0.05) / std.max(far, 1e-5)) * 0.6;
      it.at += d.vec3f(shift.x, 0, shift.y);
      it.yaw += std.clamp(shove.turn, -0.06, 0.06) * 0.6;
      it.velocity += d.vec3f(shove.kick.x, 0, shove.kick.y) * 0.7;
      it.spin = std.clamp(it.spin + shove.twist * 0.7, -6, 6);
      if (shove.bump > 0.35) {
        const knock = std.min(shove.bump, 3);
        it.squashing -= knock * 1.2;
        it.leaning += d.vec2f(shove.kick.y, -shove.kick.x) * 0.5;
      }
      it.facing = d.vec2f(std.cos(it.yaw), std.sin(it.yaw));
    });

    const kernels = {
      pick: root.createComputePipeline({ compute: pick }),
      move: root.createComputePipeline({ compute: move }),
      collide: root.createComputePipeline({ compute: collide }),
      yieldTo: root.createComputePipeline({ compute: yieldTo }),
    };
    return (pass: TgpuComputePass) => {
      kernels.pick.with(pass).dispatchWorkgroups(1);
      kernels.move.with(pass).dispatchWorkgroups(COUNT);
      for (let k = 0; k < 2; k++) {
        kernels.collide.with(pass).dispatchWorkgroups(COUNT);
        kernels.yieldTo.with(pass).dispatchWorkgroups(COUNT);
      }
    };
  };

  return {
    buffer: bodies,
    orders,
    standing,
    /** Whether a meeting is in the hand, for the water's finger to rest. */
    held: () => {
      'use gpu';
      return held.$;
    },
    /** Makes the kernels that move the meetings through `water`; call it each tick. */
    stepper: create,
    /** A meeting's body, plan and duckness, in any stage. */
    body: (i: number) => {
      'use gpu';
      return Body(seen.$[i]);
    },
    plan: (i: number) => {
      'use gpu';
      return Plan(plans.$[i]);
    },
    quacks: quacks.buffer.as('readonly'),
    /** Puts every meeting back in its slot at once. */
    reset() {
      bodies.write(placed());
    },
  };
}

export type Meetings = ReturnType<typeof createMeetings>;

/** The rotation of a body as a unit quaternion: its yaw, then its lean. */
export const poseOf = (yaw: number, lean: d.v2f) => {
  'use gpu';
  const angle = std.length(lean);
  const s = std.sin(angle / 2) / std.max(angle, 1e-5);
  const l = d.vec4f(lean.x * s, 0, lean.y * s, std.cos(angle / 2));
  const y = d.vec4f(0, std.sin(yaw / 2), 0, std.cos(yaw / 2));
  return d.vec4f(
    y.xyz * l.w + l.xyz * y.w + std.cross(l.xyz, y.xyz),
    l.w * y.w - std.dot(l.xyz, y.xyz),
  );
};

/** Hours down the page, for what is printed on it. */
export const HOUR = GRID.hour;
