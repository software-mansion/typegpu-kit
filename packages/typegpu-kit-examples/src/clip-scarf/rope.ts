// The rope the handkerchiefs make: its knots, the length the button has paid out, the hand that
// holds it, and the copied silk on its way in. One small kernel solves it in order from the hand
// to the button, so a pull reaches the button within a step however many knots lie between

import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import type { Desk } from './desk.ts';
import {
  cellOf,
  GAP,
  alongOf,
  HANGING,
  Hanks,
  NODES,
  PER_HANK,
  Points,
  ROPE,
  SIDE,
  SPAN,
  STUB,
  TAIL,
  WIDTH,
  within,
} from './silk.ts';

/** Designs the rope repeats, one per handkerchief. */
export const HISTORY = 40;
const KNOTS = ROPE + 1;

/** What the hand and the buttons ask for, written once a frame. */
export const Pull = d.struct({
  /** Where the held silk should go. */
  goal: d.vec3f,
  held: d.u32,
  /** The pointer's ray, for picking. */
  origin: d.vec3f,
  undo: d.u32,
  direction: d.vec3f,
  /** Rope the button lets peek out at rest. Below 0 it swallows the last corner. */
  home: d.f32,
  /** The slot in the button. */
  mouth: d.vec3f,
  /** How long a pull goes on by itself, in seconds. */
  momentum: d.f32,
  /** Where the copied card lies, and its design. */
  card: d.vec3f,
  copied: d.u32,
  /** Rises by 1 with each copy. */
  copies: d.u32,
  gravity: d.f32,
  time: d.f32,
  breeze: d.f32,
  /** Takes hold this far along the rope from the slot, or under the pointer at 0. */
  close: d.f32,
  /** The most rope the button pays out, for a hand that stops at something. */
  most: d.f32,
  /** The design of handkerchief `n` at `n % HISTORY`, four to a vector. */
  history: d.arrayOf(d.vec4u, HISTORY / 4),
});

export const State = d.struct({
  /** Rope paid out so far. */
  feed: d.f32,
  speed: d.f32,
  /** Rope that slips back in after a pull. */
  slip: d.f32,
  /** The number of the oldest handkerchief on the rope. */
  first: d.i32,
  /** The node held, or -1. */
  held: d.i32,
  /** Knots that have popped out of the slot. */
  popped: d.i32,
  /** Rope between the copied silk's end and the slot, its speed, and the last copy started. */
  tuck: d.f32,
  tuckSpeed: d.f32,
  copies: d.u32,
  /** How long and hard a jam has been pulled at. */
  worked: d.f32,
  hold: d.vec3f,
  /** How hard the rope strains against a knot stuck in the slot, in world units. */
  strain: d.f32,
  /** The hand's goal as the silk follows it, so that no frame rate makes it jump. */
  aim: d.vec3f,
  knots: d.arrayOf(d.vec4f, KNOTS),
  were: d.arrayOf(d.vec4f, KNOTS),
});

/** Reach of a grab in world units, and what a unit of depth counts beside it. */
const GRAB = 0.95;
const NEARER = 0.12;
/** How far the hand gets ahead before a knot pops out of the slot. */
const CATCH = 0.16;
/** Before the hanging silk the rope jams, until it has been strained this much: units × seconds. */
const JAM = 1.3;
/** Speeds, in world units a second. */
const FASTEST = 46;
/** How fast the silk's goal follows the hand's, per second. */
const FOLLOW = 70;
const REWIND = { most: 74, gain: 105 };
const TUCK = { most: 17, gain: 30 };
/** Rope wound in after a copy whose card lies `far` from the slot. */
const wound = (far: number) => far + SPAN * 0.5 + 1.2;
/** Seconds a copied silk flies until its last corner is in. */
export const tuckTime = (far: number) =>
  TUCK.most / TUCK.gain / 2 + (wound(far) + TAIL) / TUCK.most;

export function createRope(root: TgpuRoot, desk: Desk, dt: number) {
  const hand = root.createUniform(Pull);
  const state = root.createBuffer(State).$usage('storage');
  const hanks = root.createBuffer(Hanks).$usage('storage');
  const now = root.createBuffer(Points).$usage('storage');
  const was = root.createBuffer(Points).$usage('storage');
  const best = root.createMutable(d.atomic(d.u32));

  const rope = state.as('mutable');
  const list = hanks.as('mutable');
  const listIn = hanks.as('readonly');
  const points = now.as('readonly');

  const designOf = (n: number) => {
    'use gpu';
    const at = d.u32(n) % HISTORY;
    return hand.$.history[at >>> 2][at & 3];
  };

  /** Where knot `n` is kept. */
  const slotOf = (n: number) => {
    'use gpu';
    return d.u32(n) % KNOTS;
  };

  /** Mean of the silk gathered in a knot, at the `end` of handkerchief `slot`: 0 leads. */
  const gathered = (slot: number, end: number) => {
    'use gpu';
    let sum = d.vec3f();
    if (list.$[slot].kind === HANGING) {
      const corner = slot * PER_HANK + d.u32(end) * (SIDE - 1);
      return d.vec3f(points.$[corner].xyz);
    }
    const tied = d.u32(std.round(TAIL / (GAP * Math.SQRT2)));
    for (const k of std.range(3)) {
      let at = d.vec2u(tied - 1 + k, tied + 1 - k);
      if (end === 1) at = d.vec2u(SIDE - 1) - at;
      sum += points.$[slot * PER_HANK + at.y * SIDE + at.x].xyz;
    }
    return sum / 3;
  };

  const solve = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    const mouth = hand.$.mouth;
    let feed = rope.$.feed;
    let speed = rope.$.speed;
    let first = rope.$.first;
    const undo = hand.$.undo === 1;

    // The button winds the rope in, or lets it run on after a pull
    if (undo) {
      rope.$.worked = 0;
      speed = std.max(std.min(speed, 0) - REWIND.gain * dt, -REWIND.most);
      feed += speed * dt;
      let home = d.f32(STUB);
      if (first > 0) home = d.f32(first) * SPAN - TAIL - 0.1;
      if (feed <= home) {
        // Everything is inside again, so the count starts over
        feed = std.select(home, d.f32(-TAIL - 0.1), first > 0);
        first = 0;
        speed = 0;
      }
    } else if (first === 0 && feed < STUB + 0.02 && rope.$.held < 0) {
      feed += (hand.$.home - feed) * std.min(1, dt * 16);
      speed = 0;
    } else {
      speed *= std.exp(-dt / std.max(hand.$.momentum, 0.02));
      if (feed >= hand.$.most) speed = 0;
      feed += speed * dt;
      const slip = std.min(rope.$.slip, 1.6 * dt);
      if (rope.$.held < 0 && speed < 0.4) {
        feed -= slip;
        rope.$.slip -= slip;
      }
    }

    // A knot catches in the slot until the pull is hard enough
    let last = d.i32(std.floor(feed / SPAN));
    const next = rope.$.popped + 1;
    if (last >= next && next > 0 && !undo) {
      feed = d.f32(next) * SPAN - 0.01;
      last = rope.$.popped;
    }
    rope.$.popped = std.max(last, 0);
    first = std.max(first, last + 2 - ROPE);

    // Free fall of the knots, carried by the silk they gather
    for (let n = first; n <= last; n++) {
      const at = slotOf(n);
      const knot = rope.$.knots[at].xyz;
      let velocity = (knot - rope.$.were[at].xyz) / dt;
      const pace = std.length(velocity);
      velocity *= std.min(1, 70 / std.max(pace, 1e-4)) * std.exp(-dt * 3);
      velocity += d.vec3f(0, -hand.$.gravity, hand.$.gravity * 0.12) * dt;
      let p = knot + velocity * dt;
      let mean = gathered(d.u32(n) % ROPE, 0);
      if (n > first) mean = (mean + gathered(d.u32(n - 1) % ROPE, 1)) * 0.5;
      p += (mean - p) * 0.22;
      const settled = desk.contact(p, knot, 0.13);
      rope.$.were[at] = d.vec4f(knot, 0);
      rope.$.knots[at] = d.vec4f(settled, 0);
    }

    // The hand's end, then each knot towards the slot, then the loose end
    const held = rope.$.held;
    let grip = d.i32(-1);
    let rest = d.vec2f();
    let hold = d.vec3f(rope.$.hold);
    if (held >= 0) {
      grip = list.$[std.intdiv(d.u32(held), d.u32(PER_HANK))].ordinal;
      rest = d.vec2f(cellOf(d.u32(held))) * GAP;
    }
    if (hand.$.held === 0 || undo || grip < first || grip > last) {
      if (held >= 0) rope.$.slip = 0.45;
      grip = -1;
      rope.$.held = -1;
    }

    let excess = d.f32(0);
    let apart = d.f32(1);
    /** How far the hand has got past the silk it holds. */
    let ahead = d.f32(0);
    const from = rope.$.knots[slotOf(last)].xyz;
    if (grip >= 0) {
      const aim = std.mix(rope.$.aim, hand.$.goal, std.min(1, dt * FOLLOW));
      rope.$.aim = d.vec3f(aim);
      const step = aim - hold;
      ahead = std.length(step);
      hold += step * std.min(1, (FASTEST * dt) / std.max(std.length(step), 1e-4)) * 0.6;
      const at = alongOf(rest, list.$[d.u32(grip) % ROPE].kind);
      const lead = slotOf(grip);
      rope.$.knots[lead] = d.vec4f(within(rope.$.knots[lead].xyz, hold, std.max(at.x, 0.05)), 0);
      let before = d.vec3f(hold);
      let slack = std.max(SPAN - at.x, 0.05);
      for (let n = grip + 1; n <= last; n++) {
        const k = slotOf(n);
        const p = within(rope.$.knots[k].xyz, before, slack);
        rope.$.knots[k] = d.vec4f(p, 0);
        before = d.vec3f(p);
        slack = SPAN;
      }
      let out = feed - d.f32(last) * SPAN;
      if (grip === last) out = feed - d.f32(grip) * SPAN - at.x;
      apart = std.length(before - mouth);
      excess = apart - std.max(out, 0.05);
      for (let n = grip - 1; n >= first; n--) {
        const k = slotOf(n);
        rope.$.knots[k] = d.vec4f(
          within(rope.$.knots[k].xyz, rope.$.knots[slotOf(n + 1)].xyz, SPAN),
          0,
        );
      }
    } else if (last >= first) {
      // Nobody holds it, so the knots share what they lack before the slot has its say
      for (const sweep of std.range(2)) {
        for (let k = first; k < last; k++) {
          let n = k;
          if (sweep === 1) n = first + last - 1 - k;
          const a = rope.$.knots[slotOf(n)].xyz;
          const b = rope.$.knots[slotOf(n + 1)].xyz;
          const between = b - a;
          const distance = std.max(std.length(between), 1e-5);
          const over = (between * (std.max(distance - SPAN, 0) * 0.5)) / distance;
          rope.$.knots[slotOf(n)] = d.vec4f(a + over, 0);
          rope.$.knots[slotOf(n + 1)] = d.vec4f(b - over, 0);
        }
      }
      excess = std.length(from - mouth) - std.max(feed - d.f32(last) * SPAN, 0.02);
    }

    // The slot pays out what the pull lacks
    let strain = d.f32(0);
    if (excess > 0 && !undo) {
      const pulled = grip >= 0 || speed > 0.6;
      const nextAt = d.f32(last + 1) * SPAN;
      let given = std.min(excess, FASTEST * dt);
      if (!pulled) given = 0;
      const jams = designOf(last + 1) === desk.boxers;
      if (feed + given >= nextAt - 0.01) {
        if (jams) rope.$.worked += ahead * dt;
        if (rope.$.worked > JAM || (!jams && (ahead > CATCH || speed > 7))) {
          // The knot pops out with the tension it held
          rope.$.popped = last + 1;
          feed = nextAt + 0.02;
          speed = std.select(std.max(speed, 5 + ahead * 4), d.f32(4), jams);
          rope.$.worked = 0;
          given = 0;
        } else {
          given = std.max(nextAt - 0.01 - feed, 0);
        }
      }
      given = std.clamp(given, 0, std.max(hand.$.most - feed, 0));
      feed += given;
      if (given > 0) speed += (std.min(given / dt, FASTEST) - speed) * std.min(1, dt * 14);
      strain = std.max(excess - given, 0);
    }
    if (strain > 0 && grip >= 0) {
      // What the slot keeps, the held silk gives back
      const shrink = 1 - strain / std.max(apart, strain + 0.05);
      hold = mouth + (hold - mouth) * shrink;
      for (let n = grip + 1; n <= last; n++) {
        const k = slotOf(n);
        rope.$.knots[k] = d.vec4f(mouth + (rope.$.knots[k].xyz - mouth) * shrink, 0);
      }
    }
    if (grip < 0) {
      let anchor = d.vec3f(mouth);
      let slack = std.max(feed - d.f32(last) * SPAN, 0.02);
      for (let n = last; n >= first; n--) {
        const k = slotOf(n);
        const p = within(rope.$.knots[k].xyz, anchor, slack);
        rope.$.knots[k] = d.vec4f(p, 0);
        anchor = d.vec3f(p);
        slack = SPAN;
      }
    }

    rope.$.feed = feed;
    rope.$.speed = speed;
    rope.$.first = first;
    rope.$.hold = d.vec3f(hold);
    rope.$.strain = std.select(d.f32(0), ahead, strain > 0);
    if (strain <= 0) rope.$.worked *= std.exp(-dt * 0.7);

    // Tell every handkerchief where its ends are
    for (let n = first; n < first + ROPE; n++) {
      const slot = d.u32(n) % ROPE;
      const reach = feed - d.f32(n) * SPAN;
      let lead = mouth + d.vec3f(0, reach, 0);
      let trail = mouth + d.vec3f(0, reach - SPAN, 0);
      if (n <= last) lead = d.vec3f(rope.$.knots[slotOf(n)].xyz);
      else {
        rope.$.knots[slotOf(n)] = d.vec4f(mouth, 0);
        rope.$.were[slotOf(n)] = d.vec4f(mouth - d.vec3f(0, speed * dt, 0), 0);
      }
      if (n < last) trail = d.vec3f(rope.$.knots[slotOf(n + 1)].xyz);
      const design = designOf(n);
      const hank = list.$[slot];
      if (n > first) {
        const run = lead - rope.$.knots[slotOf(n - 1)].xyz;
        hank.axis = run * (1 / std.max(std.length(run), 1e-4));
      } else {
        // The loose end has no knot
        hank.axis = d.vec3f();
      }
      hank.lead = d.vec3f(lead);
      hank.trail = d.vec3f(trail);
      hank.reach = reach;
      hank.live = 1;
      hank.hold = d.vec3f(hold);
      hank.held = d.u32(std.select(0, 1, n === grip));
      hank.holdAt = d.vec2f(rest);
      hank.design = design;
      hank.kind = d.u32(std.select(0, HANGING, design === desk.boxers));
      hank.ordinal = n;
      hank.fresh = 0;
      hank.speed = speed;
      hank.fade = 0;
      if (n === first) {
        // The next pop takes this one's silk for the rope's far end
        hank.fade = std.saturate((feed - d.f32(first + ROPE - 1) * SPAN + 2.6) / 2.4);
      }
    }

    // A copied card's silk, wound in by its trailing corner
    const tuck = list.$[ROPE];
    tuck.fresh = 0;
    if (rope.$.copies !== hand.$.copies) {
      rope.$.copies = hand.$.copies;
      rope.$.tuck = std.length(hand.$.card - mouth) + SPAN * 0.5 + 1.2;
      rope.$.tuckSpeed = 0;
      tuck.live = 2;
      tuck.fresh = 1;
      tuck.design = hand.$.copied;
      tuck.kind = 0;
      tuck.ordinal = -1;
    }
    if (tuck.live === 2) {
      rope.$.tuckSpeed = std.min(rope.$.tuckSpeed + TUCK.gain * dt, TUCK.most);
      rope.$.tuck -= rope.$.tuckSpeed * dt;
      tuck.reach = rope.$.tuck;
      tuck.speed = -rope.$.tuckSpeed;
      if (rope.$.tuck < -TAIL) tuck.live = 0;
    }
  });

  // The silk nearest the pointer's ray, and among equals the nearest to the eye
  const score = tgpu.computeFn({
    workgroupSize: [64],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const node = gid.x;
    if (node >= NODES - PER_HANK) return;
    const hank = listIn.$[std.intdiv(node, d.u32(PER_HANK))];
    if (hank.live === 0 || hank.fade > 0 || points.$[node].w <= 0) return;
    const rest = d.vec2f(cellOf(node)) * GAP;
    const out = hank.reach - alongOf(rest, hank.kind).x;
    if (out < 0.12) return;
    const away = points.$[node].xyz - hand.$.origin;
    const depth = std.dot(away, hand.$.direction);
    const off = std.length(away - hand.$.direction * depth);
    if (off > GRAB && hand.$.close === 0) return;
    let cost = std.max(off - 0.08, 0) + std.max(depth - 5, 0) * NEARER;
    if (hand.$.close > 0) cost = std.abs(out - hand.$.close) + std.length(rest - WIDTH / 2) * 0.01;
    std.atomicMin(best.$, (d.u32(std.min(cost * 6000, 65534)) << 16) | node);
  });
  const take = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    const found = std.atomicExchange(best.$, 0xffffffff);
    rope.$.held = -1;
    if (found === 0xffffffff) return;
    const node = found & 0xffff;
    rope.$.held = d.i32(node);
    rope.$.hold = d.vec3f(points.$[node].xyz);
    rope.$.aim = d.vec3f(points.$[node].xyz);
  });

  const solving = root.createComputePipeline({ compute: solve });
  const scoring = root.createComputePipeline({ compute: score });
  const taking = root.createComputePipeline({ compute: take });

  // All of it starts in the sleeve, and the first corner rises in the first frame
  state.write({
    feed: -TAIL - 0.1,
    speed: 0,
    slip: 0,
    first: 0,
    held: -1,
    popped: 0,
    tuck: 0,
    tuckSpeed: 0,
    copies: 0,
    worked: 0,
    hold: d.vec3f(),
    strain: 0,
    aim: d.vec3f(),
    knots: Array.from({ length: KNOTS }, () => d.vec4f()),
    were: Array.from({ length: KNOTS }, () => d.vec4f()),
  });
  best.write(0xffffffff);

  return {
    hand,
    state,
    hanks,
    now,
    was,
    solving,
    scoring,
    taking,
  };
}
export type Rope = ReturnType<typeof createRope>;
