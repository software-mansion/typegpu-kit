import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { createContacts } from './contacts.ts';
import {
  bedAt,
  BEND,
  brace,
  DT,
  FILLING,
  inside,
  INVERTS,
  link,
  loftAt,
  REACHES,
  resist,
  rowOf,
  SHEAR,
  STRETCH,
  SUBSTEPS,
  tether,
  TURN,
} from './fabric.ts';
import {
  ACROSS,
  ALONG,
  BED,
  Body,
  CELL,
  DISC,
  FLOOR,
  LAYER,
  LIMBS,
  PARTICLES,
  SPACING,
} from './layout.ts';

const GROUP = 64;
const GROUPS = Math.ceil(PARTICLES / GROUP);

/** Metres a layer keeps from what it lies on. */
const SKIN = 0.012;
const GRAVITY = 9.8;
/** Height the duvet starts at, above the sleeper. */
const FALL = 0.84;
/** Share of speed lost a second: filling and air soak up motion. */
const DRAG = 2.4;
/** Limits on what a particle moves, in metres a second. */
const FASTEST = 11;
/** Share of the way out of a surface of its own that becomes speed. */
const LEAVES = 0.08;
/**
 * A billow: how high it lifts the duvet, how much higher the wave that runs down it, how far its
 * sides hang below its middle, its share of the way a substep, and its top speed.
 */
const BILLOW = { high: 0.45, flies: 0.5, trails: 0.7, gain: 0.006, fastest: 5 };
/** Coulomb friction against the sleeper and the sheet. */
const FRICTION = { body: 0.5, bed: 0.32 };

/**
 * Hands that can hold the duvet: the pointer, the sleeper's left and right, four that spread it
 * out again, as kicking feet do, and four along the hem.
 */
export const HANDS = 11;

export const Hand = d.struct({
  /** Where the hand takes the fabric it holds. */
  goal: d.vec3f,
  /** From 0, open, to 1. */
  grip: d.f32,
  /** The particle it holds. */
  particle: d.u32,
  /** The most it moves the fabric, in metres a second: how strong it is. */
  pull: d.f32,
  /** Metres of fabric round the particle that move with it. */
  fist: d.f32,
});

/** The pointer's ray this frame. */
export const Ray = d.struct({
  origin: d.vec3f,
  /** 1 on the frame a stroke starts, which picks the particle under the ray. */
  picks: d.u32,
  direction: d.vec3f,
  /** 1 while the freed duvet flies off, and the grip leaves the ray. */
  flies: d.u32,
  /** Metres a freed duvet carries the grip on this frame. */
  carry: d.vec3f,
  /** Counts the pointer's strokes. */
  stroke: d.u32,
});

/** World z past which the pointer carries nothing: the duvet would end up behind the sleeper. */
const HEADBOARD = -0.35;

/** The slope the pointer drags the duvet along: up and towards the foot of the bed. */
export const DRAG_SLOPE = std.normalize(d.vec3f(0, 1, -0.3));

const Tick = d.struct({ done: d.u32 });
const Picked = d.struct({ key: d.atomic(d.u32) });
const Held = d.struct({ particle: d.u32, at: d.vec3f });

export type Duvet = ReturnType<typeof createDuvet>;

/**
 * A quilted duvet: two layers of fabric with filling between them, stitched together in cells and
 * solved with extended position-based dynamics. Every substep is a Jacobi pass over the
 * constraints, then a pass that applies grips, contact with friction, speed and gravity.
 */
export function createDuvet(root: TgpuRoot) {
  const Points = d.arrayOf(d.vec4f, PARTICLES);
  /** Positions predicted for a substep, solved, and where the last substep left them. */
  const guess = root.createBuffer(Points).$usage('storage');
  const solved = root.createBuffer(Points).$usage('storage');
  const settled = root.createBuffer(Points).$usage('storage');
  const guessIn = guess.as('readonly');
  const guessOut = guess.as('mutable');
  const solvedIn = solved.as('readonly');
  const solvedOut = solved.as('mutable');
  const settledRW = settled.as('mutable');
  const settledIn = settled.as('readonly');

  const contacts = createContacts(root, settledIn);
  const bodies = root.createUniform(d.arrayOf(Body, 2));
  const hands = root.createUniform(d.arrayOf(Hand, HANDS));
  const ray = root.createUniform(Ray);
  const steps = root.createUniform(d.f32, 1);
  /** How strongly the sleeper billows the duvet back over the bed, and how far the wave is, from 0 to 1. */
  const billow = root.createUniform(d.vec2f);
  const tick = root.createMutable(Tick);
  const picked = root.createMutable(Picked);
  const heldBuffer = root.createBuffer(Held).$usage('storage');
  const held = heldBuffer.as('mutable');
  const heldIn = heldBuffer.as('readonly');

  const read = (i: number, j: number, layer: number) => {
    'use gpu';
    return d.vec4f(guessIn.$[d.u32(layer) * LAYER + d.u32(j) * ACROSS + d.u32(i)]);
  };

  /** The way up of a layer at a particle, as long as the fabric there is wide. */
  const normalAt = (i: number, j: number, layer: number) => {
    'use gpu';
    return std.cross(
      read(i, std.min(j + 1, ALONG - 1), layer).xyz - read(i, std.max(j - 1, 0), layer).xyz,
      read(std.min(i + 1, ACROSS - 1), j, layer).xyz - read(std.max(i - 1, 0), j, layer).xyz,
    );
  };

  const SIDES = [
    [1, 0],
    [-1, 0],
    [0, 1],
    [0, -1],
  ] as const;
  const CORNERS = [
    [1, 1],
    [-1, 1],
    [1, -1],
    [-1, -1],
  ] as const;

  const solve = tgpu.computeFn({
    workgroupSize: [GROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= PARTICLES) return;
    // One thread counts the substep, which the pass after this one reads
    if (gid.x === 0) {
      tick.$.done += 1;
    }
    const at = rowOf(gid.x);
    const i = d.i32(at.x);
    const j = d.i32(at.y);
    const layer = d.u32(gid.x >= LAYER);
    const p = d.vec4f(guessIn.$[gid.x]);
    let move = d.vec3f();

    for (const s of tgpu.unroll(SIDES)) {
      if (inside(i + s[0], j + s[1])) {
        move += link(p, read(i + s[0], j + s[1], layer), SPACING, STRETCH);
        move += brace(p, read(i + s[0], j + s[1], 1 - layer));
      }
      if (inside(i + s[0] * 2, j + s[1] * 2)) {
        move += link(p, read(i + s[0] * 2, j + s[1] * 2, layer), SPACING * 2, BEND);
      }
      for (const reach of tgpu.unroll(REACHES)) {
        if (inside(i + s[0] * reach[0], j + s[1] * reach[0])) {
          move += tether(
            p,
            read(i + s[0] * reach[0], j + s[1] * reach[0], layer),
            SPACING * reach[0],
            reach[1],
          );
        }
      }
    }
    for (const s of tgpu.unroll(CORNERS)) {
      if (inside(i + s[0], j + s[1])) {
        move += link(p, read(i + s[0], j + s[1], layer), SPACING * Math.SQRT2, SHEAR);
      }
    }

    const under = 1 - layer;
    const foot = read(i, j, under);
    const through = foot.xyz - p.xyz;
    const thick = std.max(std.length(through), 1e-6);
    const sewn = std.any(std.eq(at % CELL, d.vec2u()));
    const share = std.select(FILLING.strut, FILLING.thread, sewn);
    // A cushion pushed through itself is a mirror image its struts would keep, so ease it back.
    // Both ends take the sum of the layers' normals, so their moves cancel out.
    const over = normalAt(i, j, 0) + normalAt(i, j, 1);
    const out =
      over * (std.select(d.f32(-1), d.f32(1), layer === 0) / std.max(std.length(over), 1e-9));
    if (std.dot(through, out) > 0 && p.w > INVERTS) {
      move += out * TURN;
    } else {
      move += through * ((share * (thick - p.w)) / thick);
    }

    solvedOut.$[gid.x] = d.vec4f(p.xyz + move, p.w);
  });

  const finish = tgpu.computeFn({
    workgroupSize: [GROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= PARTICLES) return;
    const at = rowOf(gid.x);
    // Leaving a surface of its own moves a particle and gives it little speed
    const apart = contacts.push.$[gid.x] * ((1 - billow.$.x) / SUBSTEPS);
    const before = settledRW.$[gid.x].xyz + apart * (1 - LEAVES);
    const loft = solvedIn.$[gid.x].w;
    let p = solvedIn.$[gid.x].xyz + apart;

    if (billow.$.x > 0) {
      // The wave runs from the hem to the feet, and the layers go back to their own sides
      const along = d.f32(at.y) / (ALONG - 1);
      const wave = std.sin(std.saturate(billow.$.y * 1.7 - along * 0.7) * Math.PI);
      const side = std.select(d.f32(-0.5), d.f32(0.5), gid.x < LAYER);
      // Air gathers under the middle, and the sides trail
      const wide = (d.f32(at.x) / (ACROSS - 1)) * 2 - 1;
      const high = (BILLOW.high + BILLOW.flies * wave) * (1 - BILLOW.trails * wide * wide);
      const way = bedAt(at, high + loft * side) - p;
      const far = std.max(std.length(way), 1e-6);
      p += way * (billow.$.x * std.min(BILLOW.gain, (BILLOW.fastest * DT) / far));
    }

    // Each hand carries the fabric round the particle it holds towards its target
    for (const h of tgpu.unroll(std.range(HANDS))) {
      const hand = hands.$[h];
      if (hand.grip > 0) {
        let particle = hand.particle;
        let target = d.vec3f(hand.goal);
        if (h === 0) {
          particle = heldIn.$.particle;
          target = d.vec3f(heldIn.$.at);
        }
        const from = d.vec2f(rowOf(particle)) - d.vec2f(at);
        const off = (std.length(from) * SPACING) / hand.fist;
        // A stroke that missed the duvet holds no particle
        if (off < 1 && particle < PARTICLES) {
          const way = target - solvedIn.$[particle].xyz;
          const far = std.max(std.length(way), 1e-6);
          const reach = std.min(far, hand.pull * DT);
          const firm = 1 - off * off;
          p += way * ((reach / far) * firm * firm * hand.grip);
        }
      }
    }

    // What the sleeper's body did since the last frame, one substep of it
    const whole = steps.$;
    const share = std.saturate(d.f32(tick.$.done) / whole);
    const middle = std.mix(bodies.$[0].middle, bodies.$[1].middle, share);
    const axis = std.normalize(std.mix(bodies.$[0].axis.xyz, bodies.$[1].axis.xyz, share));
    const drift = (bodies.$[1].middle.xyz - bodies.$[0].middle.xyz) / whole;

    const off = p - middle.xyz;
    const high = std.dot(off, axis);
    const flat = off - axis * high;
    const wide = std.max(std.length(flat), 1e-6);
    const out = flat / wide;
    const sign = std.select(d.f32(-1), d.f32(1), high >= 0);
    const corner = d.vec2f(
      wide - DISC.radius - middle.w + DISC.rounding,
      std.abs(high) - DISC.half - middle.w + DISC.rounding,
    );
    const rim = std.max(corner, d.vec2f());
    const near = std.length(rim) + std.min(std.max(corner.x, corner.y), 0) - DISC.rounding - SKIN;
    if (near < 0) {
      let normal = axis * sign;
      if (corner.x > 0 && corner.y > 0) {
        normal = std.normalize(out * rim.x + axis * (sign * rim.y));
      } else if (corner.x > corner.y) {
        normal = d.vec3f(out);
      }
      p = resist(p, before, normal, -near, drift, FRICTION.body);
    }

    for (const l of std.range(LIMBS)) {
      const was = bodies.$[0].limbs[l];
      const will = bodies.$[1].limbs[l];
      const a = std.mix(was.a, will.a, share);
      const b = std.mix(was.b, will.b, share);
      const bone = b.xyz - a.xyz;
      const t = std.saturate(std.dot(p - a.xyz, bone) / std.max(std.dot(bone, bone), 1e-8));
      const spot = std.mix(a, b, t);
      const way = p - spot.xyz;
      const far = std.max(std.length(way), 1e-6);
      const deep = spot.w + SKIN - far;
      if (deep > 0) {
        const carried = std.mix(will.a.xyz - was.a.xyz, will.b.xyz - was.b.xyz, t) / whole;
        p = resist(p, before, way / far, deep, carried, FRICTION.body);
      }
    }

    // The mattress, a rounded box, and the floor
    const box = p - BED.middle;
    const q = std.abs(box) - BED.half + BED.rounding;
    const edge = std.max(q, d.vec3f());
    const from = std.length(edge) + std.min(std.max(q.x, std.max(q.y, q.z)), 0) - BED.rounding;
    if (from < SKIN) {
      let normal = d.vec3f(0, 1, 0);
      if (std.dot(edge, edge) > 1e-9) {
        normal = std.normalize(edge * std.sign(box));
      }
      p = resist(p, before, normal, SKIN - from, d.vec3f(), FRICTION.bed);
    }
    if (p.y < FLOOR + SKIN) {
      p = resist(p, before, d.vec3f(0, 1, 0), FLOOR + SKIN - p.y, d.vec3f(), FRICTION.bed);
    }

    let velocity = (p - before) / DT;
    const speed = std.length(velocity);
    velocity *= std.min(1, FASTEST / std.max(speed, 1e-6)) * (1 - DRAG * DT);
    velocity.y -= GRAVITY * DT;
    settledRW.$[gid.x] = d.vec4f(p, loft);
    guessOut.$[gid.x] = d.vec4f(p + velocity * DT, loft);
  });

  /** Holds the duvet flat over the bed, from where it falls onto the sleeper. */
  const lay = tgpu.computeFn({
    workgroupSize: [GROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= PARTICLES) return;
    const at = rowOf(gid.x);
    const loft = loftAt(at);
    const side = std.select(d.f32(-0.5), d.f32(0.5), gid.x < LAYER);
    const p = d.vec4f(bedAt(at, FALL + loft * side), loft);
    guessOut.$[gid.x] = d.vec4f(p);
    settledRW.$[gid.x] = d.vec4f(p);
  });

  /** Scores every particle by how near the pointer's ray it lies, then by how near the eye. */
  const aim = tgpu.computeFn({
    workgroupSize: [GROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= PARTICLES) return;
    const off = settledIn.$[gid.x].xyz - ray.$.origin;
    const deep = std.dot(off, ray.$.direction);
    const wide = std.length(off - ray.$.direction * deep);
    if (wide > 0.3 || deep < 0) return;
    const near = std.select(0.5 + wide, deep * 0.05, wide < SPACING);
    const key = (d.u32(std.saturate(near) * 65535) << 16) | gid.x;
    std.atomicMin(picked.$.key, key);
  });

  /** Moves what the pointer holds along a slope through where it took hold. */
  const drag = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    if (ray.$.picks === 1) {
      const key = std.atomicLoad(picked.$.key);
      std.atomicStore(picked.$.key, 0xffffffff);
      held.$.particle = PARTICLES;
      if (key !== 0xffffffff) {
        held.$.particle = key & 0xffff;
        held.$.at = d.vec3f(settledIn.$[key & 0xffff].xyz);
      }
      return;
    }
    if (ray.$.flies === 1) {
      held.$.at += ray.$.carry;
      return;
    }
    const slope = d.vec3f(DRAG_SLOPE);
    const fall = std.dot(ray.$.direction, slope);
    if (fall > -0.02) return;
    const far = std.dot(held.$.at - ray.$.origin, slope) / fall;
    if (far > 0 && far < 12) {
      const to = ray.$.origin + ray.$.direction * far;
      // Stopped at the headboard, it stays on the slope
      const back = std.max(HEADBOARD - to.z, 0);
      held.$.at = to + d.vec3f(0, (-slope.z / slope.y) * back, back);
    }
  });

  const pipelines = {
    solve: root.createComputePipeline({ compute: solve }),
    finish: root.createComputePipeline({ compute: finish }),
    lay: root.createComputePipeline({ compute: lay }),
    aim: root.createComputePipeline({ compute: aim }),
    drag: root.createComputePipeline({ compute: drag }),
  };
  picked.write({ key: 0xffffffff });

  return {
    /** Where the last substep left every particle, the top layer first. */
    points: settledIn,
    /** What the pointer holds and where it takes it. */
    held: heldIn,
    hands,
    billow,
    ray,
    bodies,

    lay(pass: TgpuComputePass) {
      pipelines.lay.with(pass).dispatchWorkgroups(GROUPS);
    },

    /** Picks the particle under the pointer's ray on a stroke's first frame, or drags it. */
    follow(pass: TgpuComputePass, picks: boolean) {
      if (picks) pipelines.aim.with(pass).dispatchWorkgroups(GROUPS);
      pipelines.drag.with(pass).dispatchWorkgroups(1);
    },

    /**
     * Runs `count` steps, over which the body moves from the last frame's pose to this one's, and
     * then `settling` more with it still.
     */
    step(pass: TgpuComputePass, count: number, settling = 0) {
      steps.write(count * SUBSTEPS);
      tick.write({ done: 0 });
      for (let k = count + settling; k > 0; k--) {
        contacts.find(pass);
        for (let part = 0; part < SUBSTEPS; part++) {
          pipelines.solve.with(pass).dispatchWorkgroups(GROUPS);
          pipelines.finish.with(pass).dispatchWorkgroups(GROUPS);
        }
      }
    },
  };
}
