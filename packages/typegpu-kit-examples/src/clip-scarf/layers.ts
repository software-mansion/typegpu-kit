// Silk against silk: a grid finds the layers near each node once a step, and every substep pushes
// them a thread's thickness apart and rubs them against each other and the knots

import { grid, type Scope } from '@typegpu/kit';
import { d, std, type TgpuComputePass } from 'typegpu';
import type { Rope } from './rope.ts';
import {
  alongOf,
  cellOf,
  fromLead,
  fromTrail,
  GAP,
  kernel,
  NODES,
  PER_HANK,
  Points,
  ROPE,
  SIDE,
  THICKNESS,
  WORKGROUP,
} from './silk.ts';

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

export function createLayers(root: Scope, rope: Rope) {
  const nowIn = rope.now.as('readonly');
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

  const turning = root.createComputePipeline({ compute: facing });
  const looking = root.createComputePipeline({ compute: look });
  const parting = root.createComputePipeline({ compute: part });
  const perNode = Math.ceil(NODES / WORKGROUP);

  return {
    /** How far each node is to move off its neighbours in the next substep. */
    pushed,
    /** The way each node faces, and its share of the silk's thickness. */
    faces,
    /** Finds the layers near each node, once a step. */
    find(pass: TgpuComputePass) {
      turning.with(pass).dispatchWorkgroups(perNode);
      cells.sort(pass);
      looking.with(pass).dispatchWorkgroups(perNode);
    },
    /** Works out how to part them, once a substep. */
    part(pass: TgpuComputePass) {
      parting.with(pass).dispatchWorkgroups(perNode);
    },
  };
}
