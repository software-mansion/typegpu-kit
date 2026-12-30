import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import {
  ACROSS,
  ALONG,
  BED,
  Body,
  CELL,
  DISC,
  FLOOR,
  HEM,
  LAYER,
  LIMBS,
  PARTICLES,
  SPACING,
  WIDTH,
} from './layout.ts';

/** Seconds per step, and the solver's substeps in it. */
export const STEP = 1 / 120;
const SUBSTEPS = 10;
const DT = STEP / SUBSTEPS;
const GROUP = 64;
const GROUPS = Math.ceil(PARTICLES / GROUP);

/** Metres the filling holds the layers apart in the middle of a cell, and at a line of stitching. */
const LOFT = 0.095;
const SEWN = 0.006;
/** Metres a layer keeps from what it lies on. */
const SKIN = 0.012;
const GRAVITY = 9.8;
/** Height the duvet starts at, above the sleeper. */
const FALL = 0.84;
/** Share of speed lost a second: filling and air soak up motion. */
const DRAG = 2.4;
/** Limits on what a particle moves, in metres a second. */
const FASTEST = 9;
/** Coulomb friction against the sleeper and the sheet. */
const FRICTION = { body: 0.5, bed: 0.32 };

/**
 * The share of a constraint's error each of its two particles takes in one Jacobi pass, from its
 * XPBD compliance in metres per newton for unit masses. `share` divides the pass between the
 * constraints that meet at a particle. With one pass a substep, what the pass moves becomes speed,
 * so the shares a zigzag feels must stay under 4/3 in all, or it grows instead of dying out.
 */
const stiffness = (compliance: number, share: number) => share / (2 + compliance / DT ** 2);

/** Fabric barely stretches, resists shear less and bending least. */
const STRETCH = stiffness(0, 0.32);
const SHEAR = stiffness(1e-6, 0.14);
const BEND = stiffness(1e-6, 0.1);
/** Constraints across 8 and 32 particles that only stop stretch carry a pull along the duvet. */
const REACHES = [
  [8, stiffness(0, 0.08)],
  [32, stiffness(0, 0.08)],
] as const;
/**
 * The filling, as struts between the layers: one straight through at every particle, stiff where it
 * is thread, and braces to the four particles round its foot, which keep the layers from sliding.
 */
const FILLING = {
  thread: stiffness(0, 0.4),
  strut: stiffness(2e-6, 0.36),
  brace: stiffness(3e-6, 0.12),
};

/** Loft in metres from which a cushion can turn inside out: near a seam there is no inside. */
const INVERTS = 0.045;
/** Metres a substep eases each side of such a cushion back: little, as it becomes speed. */
const TURN = 0.0003;

/**
 * Hands that can hold the duvet: the pointer, the sleeper's left and right, and four that spread it
 * out again, as kicking feet do.
 */
export const HANDS = 7;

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
  grip: d.f32,
});

/** The slope the pointer drags the duvet along: up and towards the foot of the bed. */
export const DRAG_SLOPE = std.normalize(d.vec3f(0, 1, -0.3));

const Tick = d.struct({ done: d.u32 });
const Picked = d.struct({ key: d.atomic(d.u32) });
const Held = d.struct({ particle: d.u32, at: d.vec3f });

export type Duvet = ReturnType<typeof createDuvet>;

const rowOf = (index: number) => {
  'use gpu';
  const flat = index % LAYER;
  return d.vec2u(flat % ACROSS, std.intdiv(flat, ACROSS));
};

/** How far apart the filling holds the layers at a particle. */
const loftAt = (at: d.v2u) => {
  'use gpu';
  const cell = d.vec2f(at % CELL) / CELL;
  const dome = cell * (1 - cell) * 4;
  return SEWN + LOFT * std.pow(dome.x * dome.y, 0.55);
};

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

  const bodies = root.createUniform(d.arrayOf(Body, 2));
  const hands = root.createUniform(d.arrayOf(Hand, HANDS));
  const ray = root.createUniform(Ray);
  const steps = root.createUniform(d.f32, 1);
  const tick = root.createMutable(Tick);
  const picked = root.createMutable(Picked);
  const heldBuffer = root.createBuffer(Held).$usage('storage');
  const held = heldBuffer.as('mutable');
  const heldIn = heldBuffer.as('readonly');

  /**
   * The correction towards `other`, `flat` metres away along the fabric. Its rest length is the
   * distance between the two in the stuffed duvet, whose layers bulge by half their loft in w.
   */
  const link = (at: d.v4f, other: d.v4f, flat: number, share: number) => {
    'use gpu';
    const way = other.xyz - at.xyz;
    const far = std.max(std.length(way), 1e-6);
    const rest = std.length(d.vec2f(flat, (other.w - at.w) * 0.5));
    return way * ((share * (far - rest)) / far);
  };

  /** As `link`, for a constraint that only pulls. */
  const tether = (at: d.v4f, other: d.v4f, flat: number, share: number) => {
    'use gpu';
    const way = other.xyz - at.xyz;
    const far = std.max(std.length(way), 1e-6);
    const rest = std.length(d.vec2f(flat, (other.w - at.w) * 0.5));
    return way * ((share * std.max(far - rest, 0)) / far);
  };

  /** The correction along a brace through the filling to a neighbour of the particle opposite. */
  const brace = (at: d.v4f, other: d.v4f) => {
    'use gpu';
    const way = other.xyz - at.xyz;
    const far = std.max(std.length(way), 1e-6);
    const rest = std.length(d.vec2f(SPACING, (other.w + at.w) * 0.5));
    return way * ((FILLING.brace * (far - rest)) / far);
  };

  const read = (i: number, j: number, layer: number) => {
    'use gpu';
    return d.vec4f(guessIn.$[d.u32(layer) * LAYER + d.u32(j) * ACROSS + d.u32(i)]);
  };

  const inside = (i: number, j: number) => {
    'use gpu';
    return i >= 0 && j >= 0 && i < ACROSS && j < ALONG;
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
    const out = over * (std.select(d.f32(-1), d.f32(1), layer === 0) / std.max(std.length(over), 1e-9));
    if (std.dot(through, out) > 0 && p.w > INVERTS) {
      move += out * TURN;
    } else {
      move += through * ((share * (thick - p.w)) / thick);
    }

    solvedOut.$[gid.x] = d.vec4f(p.xyz + move, p.w);
  });

  /** Moves `p` out of a contact and holds back its slip, where `carried` is how the surface moved. */
  const resist = (
    p: d.v3f,
    before: d.v3f,
    normal: d.v3f,
    depth: number,
    carried: d.v3f,
    friction: number,
  ) => {
    'use gpu';
    const out = p + normal * depth;
    const slip = out - before - carried;
    const along = slip - normal * std.dot(slip, normal);
    const far = std.length(along);
    return out - along * std.min(1, (friction * depth) / std.max(far, 1e-7));
  };

  const finish = tgpu.computeFn({
    workgroupSize: [GROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= PARTICLES) return;
    const at = rowOf(gid.x);
    const before = d.vec3f(settledRW.$[gid.x].xyz);
    const loft = solvedIn.$[gid.x].w;
    let p = d.vec3f(solvedIn.$[gid.x].xyz);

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
        if (off < 1) {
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
    const near =
      std.length(rim) + std.min(std.max(corner.x, corner.y), 0) - DISC.rounding - SKIN;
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
      const t = std.saturate(
        std.dot(p - a.xyz, bone) / std.max(std.dot(bone, bone), 1e-8),
      );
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
    const p = d.vec4f(
      d.f32(at.x) * SPACING - WIDTH / 2,
      FALL + loft * side,
      HEM + d.f32(at.y) * SPACING,
      loft,
    );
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
      held.$.particle = key & 0xffff;
      held.$.at = d.vec3f(settledIn.$[key & 0xffff].xyz);
      std.atomicStore(picked.$.key, 0xffffffff);
      return;
    }
    const slope = d.vec3f(DRAG_SLOPE);
    const fall = std.dot(ray.$.direction, slope);
    if (fall > -0.02) return;
    const far = std.dot(held.$.at - ray.$.origin, slope) / fall;
    if (far > 0 && far < 12) {
      held.$.at = ray.$.origin + ray.$.direction * far;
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
    held: heldBuffer,
    heldAt: heldIn,
    hands,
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
      for (let k = (count + settling) * SUBSTEPS; k > 0; k--) {
        pipelines.solve.with(pass).dispatchWorkgroups(GROUPS);
        pipelines.finish.with(pass).dispatchWorkgroups(GROUPS);
      }
    },
  };
}
