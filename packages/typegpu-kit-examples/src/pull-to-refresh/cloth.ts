import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { ACROSS, CAPACITY, Layout } from './layout.ts';

/** Seconds a step of the clock takes, and the solver's substeps in one, an even number. */
export const STEP = 1 / 120;
const SUBSTEPS = 4;
const DT = STEP / SUBSTEPS;
/** Workgroup side of the kernels over the grid. */
const GROUP = 8;

/** World units per second squared. */
const GRAVITY = 7.5;
/** How far a link gives per unit of force on it: jersey, which its own weight stretches 4%. */
const GIVE = 6e-7;
/** Strain past which the knit locks, and where it no longer gives at all. */
const LOCK = { from: 0.45, to: 0.95 };
/** Air drag along the cloth's normal and along its threads, per second. */
const DRAG = { normal: 3.2, along: 0.22 };
/** World units per second that hooked cloth moves at most, as when it is hooked back up. */
const HAUL = 11;
/** Depth of the wall behind the page, and how far the cloth stays off it. */
export const WALL = -0.42;
const SKIN = 0.012;
/** Depth of the app bar's front, and of cloth that climbs in front of it. */
export const BAR_FRONT = 0.06;
/** Cloth on the roll waits this far up behind the bar's edge. */
const TUCK = 0.05;
/** World units round the finger that it holds. */
export const GRIP = 0.15;

/** What the frame does to the cloth, eased across the frame's substeps. */
export const Rig = d.struct({
  /** Where the finger was and is, and its hold from 0 to 1. */
  handFrom: d.vec3f,
  hold: d.f32,
  handTo: d.vec3f,
  /** Substeps this frame runs. */
  substeps: d.f32,
  /** A push on the cloth: its middle, speed and radius. */
  poke: d.vec4f,
  /** Length pulled off the roll beyond the rest, before and after the frame. */
  fedFrom: d.f32,
  fedTo: d.f32,
  /** Counts frames, so the substep counter starts again. */
  serial: d.u32,
  /** Where row 0 lies in the ring of rows. */
  origin: d.u32,
  /** Rows from the top to put back on the roll at once, and rows the grip moved down by. */
  fresh: d.u32,
  moved: d.f32,
  /** Pull towards the flat page, per second. */
  ironing: d.f32,
  /** Speed of the draught, and seconds since the start. */
  wind: d.f32,
  seconds: d.f32,
  /** Scales how far the knit gives. */
  give: d.f32,
});

const Live = d.struct({
  hand: d.vec3f,
  fed: d.f32,
  /** The held point of the cloth, in columns and rows. */
  grip: d.vec2f,
  serial: d.u32,
  tick: d.u32,
});

/** A family of links: every particle and the one `reach` away, in two passes that share none. */
const Link = d.struct({
  reach: d.vec2i,
  /** Which of the two passes. */
  odd: d.u32,
  /** 0 holds the length both ways, 1 only when stretched, 2 only when squeezed. */
  holds: d.u32,
  give: d.f32,
});

const HOLDS = { always: 0, stretched: 1, squeezed: 2 };

/** Particles the longest link spans. */
const LONGEST = 16;

const LINKS = [
  // Long links carry the pull across the page in one pass, short ones shape the folds
  ...[LONGEST, 4].flatMap((stride) => [
    { reach: [0, stride], holds: HOLDS.stretched, give: 3 * stride * stride },
    { reach: [stride, 0], holds: HOLDS.stretched, give: 3 * stride * stride },
  ]),
  { reach: [2, 0], holds: HOLDS.squeezed, give: 22 },
  { reach: [0, 2], holds: HOLDS.squeezed, give: 22 },
  { reach: [2, 2], holds: HOLDS.squeezed, give: 30 },
  { reach: [2, -2], holds: HOLDS.squeezed, give: 30 },
  { reach: [1, 1], holds: HOLDS.always, give: 14 },
  { reach: [1, -1], holds: HOLDS.always, give: 14 },
  { reach: [0, 1], holds: HOLDS.always, give: 3 },
  { reach: [1, 0], holds: HOLDS.always, give: 3 },
].flatMap(({ reach, holds, give }) =>
  [0, 1].map((odd) => ({
    reach: d.vec2i(reach[0]!, reach[1]!),
    odd,
    holds,
    give: give * GIVE,
  })),
);

const sheet = tgpu.bindGroupLayout({
  now: { storage: d.arrayOf(d.vec4f), access: 'mutable' },
  before: { storage: d.arrayOf(d.vec4f), access: 'mutable' },
});
const family = tgpu.bindGroupLayout({ link: { uniform: Link } });

/**
 * A page of jersey, solved as particles and links with XPBD: small substeps, links coloured into
 * passes that share no particle, and long links that keep a long page from feeling like rubber.
 * It hangs from hooks at the app bar and comes off a roll behind it.
 */
export function createCloth(root: TgpuRoot, layout: Layout) {
  const plan = root.createUniform(Layout, layout);
  const rig = root.createUniform(Rig);
  const live = root.createBuffer(Live).$usage('storage');
  const state = live.as('mutable');
  /** 1 for each column still on its hook. */
  const hooks = root.createReadonly(d.arrayOf(d.u32, ACROSS), Array<number>(ACROSS).fill(1));

  const first = root.createBuffer(d.arrayOf(d.vec4f, CAPACITY)).$usage('storage');
  const second = root.createBuffer(d.arrayOf(d.vec4f, CAPACITY)).$usage('storage');
  const now = first.as('mutable');
  const before = second.as('mutable');
  const positions = first.as('readonly');
  const earlier = second.as('readonly');
  const sheets = [
    root.createBindGroup(sheet, { now: first, before: second }),
    root.createBindGroup(sheet, { now: second, before: first }),
  ] as const;
  const families = LINKS.map((link) => ({
    group: root.createBindGroup(family, { link: root.createUniform(Link, link) }),
    sideways: link.reach.x > 0,
  }));

  /** Where a particle lies in the buffers, whose rows are a ring. */
  const slotOf = (column: number, row: number) => {
    'use gpu';
    const turned = row + rig.$.origin;
    return std.select(turned, turned - plan.$.size.y, turned >= plan.$.size.y) * plan.$.size.x + column;
  };

  /** The row that lies in a row of the ring. */
  const rowOf = (turned: number) => {
    'use gpu';
    const row = turned + plan.$.size.y - rig.$.origin;
    return std.select(row, row - plan.$.size.y, row >= plan.$.size.y);
  };

  /** Length of cloth between a row and the app bar's slot: above 0 on the roll, below it out. */
  const woundAt = (row: number, fed: number) => {
    'use gpu';
    return plan.$.rolled - d.f32(row) * plan.$.spacing - fed;
  };

  /** Where a particle hangs on a flat page. */
  const flatAt = (column: number, wound: number) => {
    'use gpu';
    return d.vec3f(d.f32(column) * plan.$.spacing - plan.$.reach, plan.$.slot + wound, 0);
  };

  const homeOf = (column: number, wound: number) => {
    'use gpu';
    return flatAt(column, std.min(wound, TUCK));
  };

  const kernel = tgpu.computeFn({
    workgroupSize: [GROUP, GROUP],
    in: { gid: d.builtin.globalInvocationId },
  });

  const advance = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    if (state.$.serial !== rig.$.serial) {
      state.$.serial = rig.$.serial;
      state.$.tick = 0;
      state.$.grip.y += rig.$.moved;
    }
    state.$.tick += 1;
    const along = std.saturate(d.f32(state.$.tick) / std.max(rig.$.substeps, 1));
    state.$.hand = std.mix(rig.$.handFrom, rig.$.handTo, along);
    state.$.fed = std.mix(rig.$.fedFrom, rig.$.fedTo, along);
  });

  /** Position in the last substep, for the neighbours that give a particle its normal. */
  const wasAt = (column: number, row: number) => {
    'use gpu';
    const last = plan.$.size - 1;
    const c = std.min(d.u32(std.max(column, 0)), last.x);
    const r = std.min(d.u32(std.max(row, 0)), last.y);
    return sheet.$.now[slotOf(c, r)].xyz;
  };

  const predict = kernel(({ gid }) => {
    'use gpu';
    if (gid.x >= plan.$.size.x || gid.y >= plan.$.size.y) {
      return;
    }
    const slot = slotOf(gid.x, gid.y);
    const wound = woundAt(gid.y, state.$.fed);
    const at = sheet.$.now[slot].xyz;

    if (wound > 0) {
      const home = homeOf(gid.x, wound);
      let next = d.vec3f(home);
      if (hooks.$[gid.x] === 0) {
        // Off its hooks, the page ends here: what is left on the roll stays with its edge
        const edge = d.u32(std.ceil((plan.$.rolled - state.$.fed) / plan.$.spacing + 0.01));
        next = sheet.$.now[slotOf(gid.x, std.min(edge, plan.$.size.y - 1))].xyz;
      } else if (gid.y >= rig.$.fresh) {
        const way = home - at;
        next = at + way * std.min(1, (HAUL * DT) / std.max(std.length(way), 1e-6));
      }
      sheet.$.before[slot] = d.vec4f(next, 0);
      return;
    }

    const c = d.i32(gid.x);
    const r = d.i32(gid.y);
    const across = wasAt(c + 1, r) - wasAt(c - 1, r);
    const down = wasAt(c, r - 1) - wasAt(c, r + 1);
    const facing = std.cross(across, down);
    const normal = facing / std.max(std.length(facing), 1e-9);

    let velocity = (at - sheet.$.before[slot].xyz) / DT;
    if (state.$.tick === 1 && rig.$.poke.w > 0) {
      const off = at.xy - rig.$.poke.xy;
      velocity.z += rig.$.poke.z * std.exp(-std.dot(off, off) / (rig.$.poke.w * rig.$.poke.w));
    }
    const gust = d.vec3f(
      0.35 * std.sin(rig.$.seconds * 1.1 + at.y * 1.7),
      0,
      0.6 + 0.4 * std.sin(rig.$.seconds * 1.9 + at.x * 2.1 + at.y * 1.3),
    );
    const flow = velocity - gust * rig.$.wind;
    const pressure = std.dot(normal, flow);
    velocity -= normal * (pressure * std.min(DRAG.normal * DT, 0.5));
    velocity *= 1 - DRAG.along * DT;
    velocity.y -= GRAVITY * DT;

    let next = at + velocity * DT;
    next += (flatAt(gid.x, wound) - next) * std.min(rig.$.ironing * DT, 1);
    sheet.$.before[slot] = d.vec4f(next, 0);
  });

  /** Rows a link's upper end lies above the page's lower edge. */
  const weightBelow = (row: number) => {
    'use gpu';
    return d.f32(plan.$.size.y) - d.f32(row);
  };

  const solve = kernel(({ gid }) => {
    'use gpu';
    const link = family.$.link;
    // Each pass takes every other run of `stride` particles along the link's main direction
    const stride = d.u32(std.max(link.reach.x, link.reach.y));
    let column = gid.x;
    let row = gid.y;
    if (link.reach.x > 0) {
      column = std.intdiv(gid.x, stride) * stride * 2 + (gid.x % stride) + link.odd * stride;
    } else {
      row = std.intdiv(gid.y, stride) * stride * 2 + (gid.y % stride) + link.odd * stride;
    }
    const otherColumn = d.i32(column) + link.reach.x;
    const otherRow = d.i32(row) + link.reach.y;
    const size = d.vec2i(plan.$.size);
    if (d.i32(column) >= size.x || d.i32(row) >= size.y) {
      return;
    }
    if (otherColumn >= size.x || otherRow < 0 || otherRow >= size.y) {
      return;
    }

    const fed = state.$.fed;
    const woundA = woundAt(row, fed);
    const woundB = woundAt(d.u32(otherRow), fed);
    const heldA = woundA > 0;
    const heldB = woundB > 0;
    if (heldA && heldB) {
      return;
    }
    if ((heldA && hooks.$[column] === 0) || (heldB && hooks.$[d.u32(otherColumn)] === 0)) {
      return;
    }

    const a = slotOf(column, row);
    const b = slotOf(d.u32(otherColumn), d.u32(otherRow));
    // On the roll the cloth goes on straight up, as far as a long link needs
    const up = d.vec3f(0, 1, 0);
    const from = sheet.$.now[a].xyz + up * std.max(woundA - TUCK, 0);
    const to = sheet.$.now[b].xyz + up * std.max(woundB - TUCK, 0);
    const way = to - from;
    const length = std.max(std.length(way), 1e-7);

    // Its own weight stretches the page to the length it is printed at
    let rest = std.length(d.vec2f(link.reach)) * plan.$.spacing;
    if (link.reach.y !== 0) {
      const sag = (GIVE * GRAVITY * weightBelow(row)) / plan.$.spacing;
      rest /= 1 + sag;
    }
    const error = length - rest;
    if ((link.holds === 1 && error < 0) || (link.holds === 2 && error > 0)) {
      return;
    }
    const locked = std.smoothstep(LOCK.from, LOCK.to, error / rest);
    const give = (link.give * rig.$.give * (1 - locked)) / (DT * DT);
    const massA = std.select(d.f32(1), d.f32(0), heldA);
    const massB = std.select(d.f32(1), d.f32(0), heldB);
    const push = way * (error / length / (massA + massB + give));
    if (!heldA) {
      sheet.$.now[a] += d.vec4f(push, 0);
    }
    if (!heldB) {
      sheet.$.now[b] -= d.vec4f(push, 0);
    }
  });

  const collide = kernel(({ gid }) => {
    'use gpu';
    if (gid.x >= plan.$.size.x || gid.y >= plan.$.size.y || woundAt(gid.y, state.$.fed) > 0) {
      return;
    }
    const slot = slotOf(gid.x, gid.y);
    let at = d.vec3f(sheet.$.now[slot].xyz);
    if (rig.$.hold > 0) {
      const off = (d.vec2f(gid.xy) - state.$.grip) * plan.$.spacing;
      const held = 1 - std.smoothstep(0.35, 1, std.length(off) / GRIP);
      // The fingertip gathers the cloth it holds
      const goal = state.$.hand + d.vec3f(off.x, -off.y, 0) * 0.62;
      at += (goal - at) * (held * rig.$.hold);
    }
    if (at.z < WALL + SKIN) {
      at.z = WALL + SKIN;
      const old = sheet.$.before[slot].xyz;
      sheet.$.before[slot] = d.vec4f(std.mix(old, at, d.vec3f(0.35, 0.35, 1)), 0);
    }
    if (at.y > plan.$.slot + 0.03 && at.z < BAR_FRONT + SKIN) {
      at.z = BAR_FRONT + SKIN;
    }
    sheet.$.now[slot] = d.vec4f(at, 0);
  });

  /** Takes hold of the particle nearest the finger, seen from the eye. */
  const nearest = root.createMutable(d.atomic(d.u32), 0xffffffff);
  const eye = root.createUniform(d.vec4f);
  const seek = kernel(({ gid }) => {
    'use gpu';
    if (gid.x >= plan.$.size.x || gid.y >= plan.$.size.y || woundAt(gid.y, rig.$.fedFrom) > 0) {
      return;
    }
    const off = sheet.$.now[slotOf(gid.x, gid.y)].xyz - eye.$.xyz;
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
    state.$.grip = d.vec2f(
      d.f32(found % plan.$.size.x),
      d.f32(std.intdiv(found, plan.$.size.x)),
    );
    std.atomicStore(nearest.$, 0xffffffff);
  });

  /** Puts the whole page where it hangs, or what is out of reach onto the roll. */
  const lay = kernel(({ gid }) => {
    'use gpu';
    if (gid.x >= plan.$.size.x || gid.y >= plan.$.size.y) {
      return;
    }
    const at = d.vec4f(homeOf(gid.x, woundAt(gid.y, rig.$.fedTo)), 0);
    const slot = slotOf(gid.x, gid.y);
    sheet.$.now[slot] = d.vec4f(at);
    sheet.$.before[slot] = d.vec4f(at);
  });

  const kernels = {
    advance: root.createComputePipeline({ compute: advance }),
    predict: root.createComputePipeline({ compute: predict }),
    solve: root.createComputePipeline({ compute: solve }),
    collide: root.createComputePipeline({ compute: collide }),
    seek: root.createComputePipeline({ compute: seek }),
    take: root.createComputePipeline({ compute: take }),
    lay: root.createComputePipeline({ compute: lay }),
  };

  const hooked = new Uint32Array(ACROSS).fill(1);
  let shape = layout;
  /** Set to lay the page flat before the next step. */
  let laying = true;
  let reaching = false;

  const groups = (pairs: boolean) => [
    // A pass over pairs visits the first of each, padded by half a run of the longest link
    Math.ceil((shape.size.x + (pairs ? LONGEST : 0)) / GROUP),
    Math.ceil((shape.size.y + (pairs ? LONGEST : 0)) / GROUP),
  ] as const;

  return {
    plan,
    rig,
    live,
    /** Hooks a column up or takes it off. */
    hook(column: number, on: boolean) {
      const value = on ? 1 : 0;
      if (hooked[column] === value) return;
      hooked[column] = value;
      hooks.write(hooked);
    },
    /** Lays a page of another shape. */
    fit(next: Layout) {
      shape = next;
      plan.write(next);
      laying = true;
    },
    /** Lays the page anew at the next step, as `rig.fedTo` has it. */
    relay() {
      laying = true;
    },
    /** Takes hold of the cloth under the finger at `rig.handFrom`, seen from `from`, at the next step. */
    grab(from: ArrayLike<number>) {
      eye.write(d.vec4f(from[0]!, from[1]!, from[2]!, 0));
      reaching = true;
    },
    substepsIn: (steps: number) => steps * SUBSTEPS,
    /** Where a particle is after the steps, for kernels and vertices. */
    at: (column: number, row: number) => {
      'use gpu';
      return positions.$[slotOf(column, row)].xyz;
    },
    /** Where it was a substep before. */
    wasAt: (column: number, row: number) => {
      'use gpu';
      return earlier.$[slotOf(column, row)].xyz;
    },
    woundAt,
    rowOf,
    /** Where the particles are after a step and were a substep before, for kernels to move. */
    now,
    before,

    /** Runs `steps` steps, with `between` after each. */
    record(pass: TgpuComputePass, steps: number, between?: (pass: TgpuComputePass) => void) {
      const [across, down] = groups(false);
      if (laying) {
        kernels.lay.with(pass).with(sheets[0]).dispatchWorkgroups(across, down);
        laying = false;
      }
      if (reaching) {
        kernels.seek.with(pass).with(sheets[0]).dispatchWorkgroups(across, down);
        kernels.take.with(pass).dispatchWorkgroups(1);
        reaching = false;
      }
      for (let i = 0; i < steps * SUBSTEPS; i++) {
        kernels.advance.with(pass).dispatchWorkgroups(1);
        kernels.predict.with(pass).with(sheets[i % 2]!).dispatchWorkgroups(across, down);
        const sheeted = kernels.solve.with(pass).with(sheets[(i + 1) % 2]!);
        for (const { group, sideways } of families) {
          const [x, y] = groups(true);
          sheeted
            .with(group)
            .dispatchWorkgroups(sideways ? Math.ceil(x / 2) : across, sideways ? down : Math.ceil(y / 2));
        }
        kernels.collide.with(pass).with(sheets[(i + 1) % 2]!).dispatchWorkgroups(across, down);
        if (between && i % SUBSTEPS === SUBSTEPS - 1) between(pass);
      }
    },
  };
}
export type Cloth = ReturnType<typeof createCloth>;
