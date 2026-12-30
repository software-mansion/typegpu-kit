// Silk as XPBD cloth: every handkerchief is a grid of nodes that 3 × 3 patches in four colours keep
// at their rest lengths, with limits to its knots, the hand and the slot, so that nothing
// stretches along the rope, and contact with the page and with every other layer of silk

import { clock, grid, type Scope } from '@typegpu/kit';
import { d, std, tgpu, type TgpuComputePass } from 'typegpu';
import { cutBoxers } from './designs.ts';
import type { Desk } from './desk.ts';
import type { Rope } from './rope.ts';
import {
  alongOf,
  cellOf,
  foldAt,
  fromLead,
  fromSlot,
  fromTrail,
  GAP,
  HANGING,
  HANKS,
  NODES,
  PER_HANK,
  Points,
  ROPE,
  SIDE,
  THICKNESS,
  WIDTH,
  within,
} from './silk.ts';

export const STEP = 1 / 120;
const SUBSTEPS = 4;
/** Steps a frame takes at most, and the seconds they hold. */
const STEPS = 4;
export const LONGEST = STEP * STEPS;
export const DT = STEP / SUBSTEPS;

/** XPBD compliance, in world units per unit of force: along the threads, on the bias, and bent. */
const COMPLIANCE = { thread: 0, bias: 6e-6, bend: 1.2e-4 };
/** Air drag per second, across the silk and along it. */
const DRAG = { across: 7, along: 0.9 };
/** Pull of the air that fans flying silk open, in world units a second squared. */
const SPREAD = 46;
/** Rows of nodes in a waistband. */
const BAND = 8;
/** Cloth kept past the cut of what hangs, as a share of the square. */
const SPARE = 0.09;
/** Top speed of a node, in world units a second. */
const FASTEST = 80;
/** Neighbours a node keeps for a step, and how far it looks for them. */
const NEAR = 14;
const LOOK = THICKNESS * 1.75;
/** Rest distance from a knot or the slot over which the silk gains its full thickness. */
const GATHERED = 1.5;
/** Radius of a knot. */
const KNOT = 0.24;
/** Share of sliding that silk on silk loses in a substep. */
const RUB = 0.05;
const NOBODY = 0xffffffff;
/** The space silk collides with itself in. */
const ROOM = { low: d.vec3f(-10.5, -0.1, -10.5), size: d.vec3f(21, 3.2, 21) };
const WORKGROUP = 64;

/** Pairs of nodes in a 3 × 3 patch, and how far apart they rest: threads, bias and bend. */
const PAIRS: d.v2u[] = [];
const KINDS: number[] = [];
for (let y = 0; y < 3; y++) {
  for (let x = 0; x < 3; x++) {
    const pair = (dx: number, dy: number, kind: number) => {
      if (x + dx < 0 || x + dx > 2 || y + dy > 2) return;
      PAIRS.push(d.vec2u(y * 3 + x, (y + dy) * 3 + x + dx));
      KINDS.push(kind);
    };
    pair(1, 0, 0);
    pair(0, 1, 0);
    pair(1, 1, 1);
    pair(-1, 1, 1);
    pair(2, 0, 2);
    pair(0, 2, 2);
  }
}
const pairs = tgpu.const(d.arrayOf(d.vec2u, PAIRS.length), PAIRS);
const kinds = tgpu.const(d.arrayOf(d.u32, KINDS.length), KINDS);
const rests = tgpu.const(d.arrayOf(d.f32, 3), [GAP, GAP * Math.SQRT2, GAP * 2]);
const stiffness = tgpu.const(d.arrayOf(d.f32, 3), [
  COMPLIANCE.thread / DT ** 2,
  COMPLIANCE.bias / DT ** 2,
  COMPLIANCE.bend / DT ** 2,
]);

const patchLayout = tgpu.bindGroupLayout({ corner: { uniform: d.vec2i } });
/** Patches of one colour across a handkerchief, every fourth node. */
const PATCHES = Math.ceil(SIDE / 4);

const kernel = tgpu.computeFn({
  workgroupSize: [WORKGROUP],
  in: { gid: d.builtin.globalInvocationId },
});

export function createCloth(root: Scope, rope: Rope, desk: Desk) {
  const { hand } = rope;
  const now = rope.now.as('mutable');
  const nowIn = rope.now.as('readonly');
  const was = rope.was.as('mutable');
  const wasIn = rope.was.as('readonly');
  const hanks = rope.hanks.as('readonly');
  const pushed = root.createBuffer(Points).$usage('storage');
  const pushes = pushed.as('mutable');
  const faces = root.createBuffer(Points).$usage('storage');
  const faceOut = faces.as('mutable');
  const faceIn = faces.as('readonly');
  const near = root.createBuffer(d.arrayOf(d.u32, NODES * NEAR)).$usage('storage');
  const nearOut = near.as('mutable');
  const nearIn = near.as('readonly');

  /** Ends a substep and begins the next: contacts and limits, then the velocity they leave. */
  const move = kernel(({ gid }) => {
    'use gpu';
    const node = gid.x;
    if (node >= NODES) return;
    const slot = std.intdiv(node, d.u32(PER_HANK));
    const hank = hanks.$[slot];
    if (hank.live === 0) {
      now.$[node] = d.vec4f(0, -30, 0, 0);
      was.$[node] = d.vec4f(0, -30, 0, 0);
      return;
    }
    const rest = d.vec2f(cellOf(node)) * GAP;
    const along = alongOf(rest, hank.kind);
    const out = hank.reach - along.x;

    if (hank.fresh === 1) {
      // Printed flat on its card, half size, so it blooms as it lifts off
      const flat = d.vec3f(WIDTH * Math.SQRT1_2 - (rest.x + rest.y) * Math.SQRT1_2, 0, -along.y);
      const at = hand.$.card + flat * 0.48 + d.vec3f(0, 0.06, 0);
      now.$[node] = d.vec4f(at, 1);
      was.$[node] = d.vec4f(at - d.vec3f(0, 5 * DT, 0), 1);
      return;
    }

    const fold = foldAt(along.y);
    if (out <= 0) {
      // Still in the sleeve, folded, and moving with the rope
      const at = hand.$.mouth + fold + d.vec3f(0, std.max(out, -8), 0);
      now.$[node] = d.vec4f(at, 0);
      was.$[node] = d.vec4f(at - d.vec3f(0, hank.speed * DT, 0), 0);
      return;
    }

    if (hank.kind === HANGING && cutBoxers(rest / WIDTH) > SPARE) {
      // Cut away, past the threads that shape the hem
      now.$[node] = d.vec4f(0, -30, 0, -1);
      was.$[node] = d.vec4f(0, -30, 0, -1);
      return;
    }

    const start = was.$[node].xyz;
    let p = now.$[node].xyz + pushes.$[node].xyz;
    if (hank.live === 1) {
      if (hank.ordinal !== 0) p = within(p, hank.lead, fromLead(rest, hank.kind));
      p = within(p, hank.trail, fromTrail(rest, hank.kind));
      if (hank.held === 1) {
        p = within(p, hank.hold, std.max(std.length(rest - hank.holdAt) - 0.04, 0.02));
      }
    }
    p = within(p, hand.$.mouth + fold, fromSlot(rest, hank.kind, out, hank.reach));
    p = desk.contact(p, start, THICKNESS * 0.5);

    let velocity = (p - start) / DT;
    velocity *= std.min(1, FASTEST / std.max(std.length(velocity), 1e-4));
    // Silk parachutes: the air holds it across its face far more than along it
    const t = hand.$.time;
    const gust = std.sin(p.x * 0.55 + t * 0.9) * std.sin(p.z * 0.6 - t * 0.7) + 0.35;
    const wind = d.vec3f(gust * 0.8, gust * 0.9, gust * -0.35) * hand.$.breeze;
    const relative = velocity - wind * std.smoothstep(0.1, 1.2, p.y);
    const face = faceIn.$[node].xyz;
    const across = face * std.dot(relative, face);
    velocity -= across * (1 - std.exp(-DRAG.across * DT));
    velocity -= (relative - across) * (1 - std.exp(-DRAG.along * DT));
    let weight = d.vec3f(0, -hand.$.gravity, hand.$.gravity * 0.12);
    if (hank.live === 2) weight = d.vec3f(0, hand.$.gravity * 0.35, 0);
    else {
      // Air caught under silk that flies fans it out to both sides, print up. What hangs by its
      // waistband blows towards the viewer
      const run = hank.lead - hank.trail;
      const side = d.vec3f(run.z, 0, -run.x) / std.max(std.length(run), 0.5);
      let fan = std.clamp(along.y * 1.5, -1, 1) * SPREAD;
      let way = d.vec3f(side);
      if (hank.kind === HANGING) {
        fan = SPREAD * 1.7 * (rest.y / WIDTH);
        way = d.vec3f(0, 0, 1);
      }
      weight += way * (fan * std.smoothstep(0.12, 0.8, p.y));
    }
    velocity += weight * DT;
    was.$[node] = d.vec4f(p, 1);
    now.$[node] = d.vec4f(p + velocity * DT, 1);
  });

  /** Solves one 3 × 3 patch pair by pair. Patches of a colour share no node. */
  const relax = kernel(({ gid }) => {
    'use gpu';
    const across = d.u32(PATCHES);
    const each = across * across;
    if (gid.x >= each * HANKS) return;
    const slot = std.intdiv(gid.x, each);
    if (hanks.$[slot].live === 0) return;
    const local = gid.x % each;
    const corner =
      d.vec2i(d.vec2u(local % across, std.intdiv(local, across))) * 4 + patchLayout.$.corner;
    const p = d.arrayOf(d.vec4f, 9)();
    let any = false;
    for (const k of std.range(9)) {
      const at = corner + d.vec2i(d.i32(k % 3), d.i32(std.intdiv(k, d.u32(3))));
      p[k] = d.vec4f(0, 0, 0, -1);
      if (at.x >= 0 && at.y >= 0 && at.x < SIDE && at.y < SIDE) {
        p[k] = d.vec4f(now.$[slot * PER_HANK + d.u32(at.y * SIDE + at.x)]);
        any = any || p[k].w > 0;
      }
    }
    if (!any) return;
    // The waistband is elastic, and stays flat
    const elastic = hanks.$[slot].kind === HANGING && corner.y < BAND;
    for (const k of std.range(PAIRS.length)) {
      const pair = pairs.$[k];
      const a = d.vec4f(p[pair.x]);
      const b = d.vec4f(p[pair.y]);
      const weight = a.w + b.w;
      const kind = kinds.$[k];
      const apart = a.xyz - b.xyz;
      const distance = std.length(apart);
      const off = distance - rests.$[kind];
      // Nodes off the grid weigh -1, and bent silk only resists folding
      if (std.min(a.w, b.w) < 0 || weight === 0) continue;
      if (distance < 1e-5 || (kind === 2 && off > 0)) continue;
      const give = std.select(stiffness.$[kind], d.f32(0), elastic);
      const fix = apart * (off / distance / (weight + give));
      p[pair.x] = d.vec4f(a.xyz - fix * a.w, a.w);
      p[pair.y] = d.vec4f(b.xyz + fix * b.w, b.w);
    }
    for (const k of std.range(9)) {
      const at = corner + d.vec2i(d.i32(k % 3), d.i32(std.intdiv(k, d.u32(3))));
      if (at.x >= 0 && at.y >= 0 && at.x < SIDE && at.y < SIDE && p[k].w > 0) {
        now.$[slot * PER_HANK + d.u32(at.y * SIDE + at.x)] = d.vec4f(p[k]);
      }
    }
  });

  /** How much of its thickness silk has at a node: less where a knot or the slot gathers it. */
  const loft = (node: number) => {
    'use gpu';
    const hank = hanks.$[std.intdiv(node, d.u32(PER_HANK))];
    const rest = d.vec2f(cellOf(node)) * GAP;
    const along = alongOf(rest, hank.kind).x;
    const tie = std.min(fromLead(rest, hank.kind), fromTrail(rest, hank.kind));
    return std.smoothstep(0.1, GATHERED, std.min(tie, hank.reach - along));
  };

  /** The way each node faces, for the air's drag. */
  const facing = kernel(({ gid }) => {
    'use gpu';
    const node = gid.x;
    if (node >= NODES) return;
    if (nowIn.$[node].w <= 0) return;
    const first = node - (node % PER_HANK);
    const at = cellOf(node);
    const low = d.vec2u(std.max(at.x, 1) - 1, std.max(at.y, 1) - 1);
    const high = std.min(at + 1, d.vec2u(SIDE - 1));
    const right =
      nowIn.$[first + at.y * SIDE + high.x].xyz - nowIn.$[first + at.y * SIDE + low.x].xyz;
    const down =
      nowIn.$[first + high.y * SIDE + at.x].xyz - nowIn.$[first + low.y * SIDE + at.x].xyz;
    const face = std.cross(down, right);
    faceOut.$[node] = d.vec4f(face / std.max(std.length(face), 1e-6), loft(node));
  });

  const cells = grid.create(
    root,
    { capacity: NODES },
    {
      ...ROOM,
      sight: LOOK,
      item: d.vec4f,
      position: (i: number) => {
        'use gpu';
        const p = nowIn.$[i];
        // Silk in the sleeve waits apart, under a ceiling nothing visits
        if (p.w <= 0) {
          const row = std.intdiv(d.u32(i), d.u32(180));
          const at = d.vec3f(d.f32(d.u32(i) % 180), -d.f32(row & 1), d.f32(row >>> 1));
          return ROOM.low + d.vec3f(0, ROOM.size.y, 0) + at * LOOK;
        }
        return d.vec3f(p.xyz);
      },
      itemOf: (i: number) => {
        'use gpu';
        return d.vec4f(nowIn.$[i].xyz, d.f32(i));
      },
    },
  );

  /** Lists the layers near each node, which its substeps then keep apart. */
  const look = kernel(({ gid }) => {
    'use gpu';
    const node = gid.x;
    if (node >= NODES) return;
    let count = d.u32(0);
    const me = nowIn.$[node];
    if (me.w > 0 && faceIn.$[node].w > 0.02) {
      const mine = std.intdiv(node, d.u32(PER_HANK));
      const cell = d.vec2i(cellOf(node));
      const walk = d.ref(cells.around(me.xyz));
      while (count < NEAR && cells.next(walk)) {
        const item = cells.neighbour(walk);
        const other = d.u32(item.w);
        const away = item.xyz - me.xyz;
        if (std.dot(away, away) > LOOK * LOOK) continue;
        if (std.intdiv(other, d.u32(PER_HANK)) === mine) {
          const steps = std.abs(d.vec2i(cellOf(other)) - cell);
          if (std.max(steps.x, steps.y) <= 2) continue;
        }
        nearOut.$[node * NEAR + count] = other;
        count += 1;
      }
    }
    if (count < NEAR) nearOut.$[node * NEAR + count] = NOBODY;
  });

  /** Pushes a node off the layers near it, and rubs it against them. */
  const part = kernel(({ gid }) => {
    'use gpu';
    const node = gid.x;
    if (node >= NODES) return;
    if (nowIn.$[node].w <= 0) {
      pushes.$[node] = d.vec4f();
      return;
    }
    const p = nowIn.$[node].xyz;
    const moved = p - wasIn.$[node].xyz;
    const mine = faceIn.$[node].w;
    let push = d.vec3f();
    let count = d.f32(0);
    for (const k of std.range(NEAR)) {
      const other = nearIn.$[node * NEAR + k];
      if (other === NOBODY) break;
      const q = nowIn.$[other].xyz;
      const away = p - q;
      const theirs = faceIn.$[other];
      const apart = THICKNESS * std.min(mine, theirs.w);
      let distance = std.length(away);
      if (distance < 1e-6) continue;
      let normal = away / distance;
      // Over the middle of their threads, off the other layer's face rather than its nodes
      const over = std.dot(away, theirs.xyz);
      if (distance < GAP) {
        distance = std.abs(over);
        normal = theirs.xyz * std.select(d.f32(-1), d.f32(1), over >= 0);
      }
      if (distance >= apart) continue;
      const slide = moved - (q - wasIn.$[other].xyz);
      push += normal * ((apart - distance) * 0.5) - (slide - normal * std.dot(slide, normal)) * RUB;
      count += 1;
    }
    // Knots are solid to all but the silk they tie
    const mySlot = std.intdiv(node, d.u32(PER_HANK));
    const ordinal = hanks.$[mySlot].ordinal;
    for (const k of std.range(ROPE)) {
      const knot = hanks.$[k];
      const away = p - knot.lead;
      const distance = std.length(away);
      const own = std.abs(knot.ordinal - ordinal) <= 1;
      if (
        distance > KNOT ||
        distance < 1e-5 ||
        own ||
        std.length(knot.axis) < 0.5 ||
        knot.reach < 0
      )
        continue;
      push += (away / distance) * (KNOT - distance);
      count += 1;
    }
    push *= 1.35 / std.max(count, 1.35);
    pushes.$[node] = d.vec4f(
      push * std.min(1, (THICKNESS * 0.35) / std.max(std.length(push), 1e-6)),
      0,
    );
  });

  const moving = root.createComputePipeline({ compute: move });
  const relaxing = root.createComputePipeline({ compute: relax });
  const turning = root.createComputePipeline({ compute: facing });
  const looking = root.createComputePipeline({ compute: look });
  const parting = root.createComputePipeline({ compute: part });

  // Four colours of patches, from even nodes in one substep and odd ones in the next
  const corners = [0, 1].map((odd) =>
    [
      [0, 0],
      [2, 0],
      [0, 2],
      [2, 2],
    ].map(([x, y]) => {
      const corner = root.createUniform(d.vec2i, d.vec2i(x! - odd, y! - odd));
      return root.createBindGroup(patchLayout, { corner: corner.buffer });
    }),
  );

  const perNode = Math.ceil(NODES / WORKGROUP);
  const perPatch = Math.ceil((PATCHES ** 2 * HANKS) / WORKGROUP);
  const sim = clock.fixedStep({ step: STEP, maxSteps: STEPS });
  let substep = 0;

  const step = (pass: TgpuComputePass) => {
    turning.with(pass).dispatchWorkgroups(perNode);
    cells.sort(pass);
    looking.with(pass).dispatchWorkgroups(perNode);
    for (let k = 0; k < SUBSTEPS; k++) {
      parting.with(pass).dispatchWorkgroups(perNode);
      rope.solving.with(pass).dispatchWorkgroups(1);
      moving.with(pass).dispatchWorkgroups(perNode);
      for (const corner of corners[substep % 2]!) {
        relaxing.with(pass).with(corner).dispatchWorkgroups(perPatch);
      }
      substep++;
    }
  };

  return {
    /** Picks what the pointer takes hold of, before the frame's steps. */
    pick(pass: TgpuComputePass) {
      rope.scoring.with(pass).dispatchWorkgroups(Math.ceil((ROPE * PER_HANK) / WORKGROUP));
      rope.taking.with(pass).dispatchWorkgroups(1);
    },
    /** Runs `seconds` of steps at once, outside the clock. */
    warm(pass: TgpuComputePass, seconds: number) {
      for (let k = 0; k < Math.round(seconds / STEP); k++) step(pass);
    },
    /** Runs the steps `dt` seconds hold and returns how many. */
    update(pass: TgpuComputePass, dt: number) {
      const steps = sim.update(dt);
      for (let k = 0; k < steps; k++) step(pass);
      return steps;
    },
  };
}
export type Cloth = ReturnType<typeof createCloth>;
