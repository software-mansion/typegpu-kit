/**
 * Every piece of washing as one XPBD cloth on the GPU: particles joined by threads, shear and
 * bends, solved batch by batch over small substeps, blown by the wind and held by pegs or a hand.
 */

import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import type { Wind } from './wind.ts';
import { NONE, type Pattern, type Range } from './tailor.ts';
import type { Piece } from './pieces.ts';

const WORKGROUP = 64;
/** Seconds of a step, and the substeps it is solved in. */
export const STEP = 1 / 120;
const SUBSTEPS = 7;
const H = STEP / SUBSTEPS;
/** Particles never outrun this, in metres a second, however hard a hand shakes them. */
const FASTEST = 16;
/** The hand's reach on the cloth from the point it took, in metres. */
const GRIP = 0.09;
const GRAVITY = 9.8;

const Thread = d.struct({
  uv: d.vec2f,
  piece: d.u32,
  peg: d.u32,
  /** The particles left, right, above and below, itself where the cloth ends. */
  beside: d.vec4u,
  /** 1 on the front of a sewn piece, -1 on its back, 0 on a single cloth. */
  side: d.f32,
});

const Joint = d.struct({ a: d.u32, b: d.u32, rest: d.f32, give: d.f32 });

/** How a piece moves this frame. */
export const Motion = d.struct({
  /** The middle of its top edge, where it is laid out afresh. */
  origin: d.vec3f,
  /** The share of gravity it feels. */
  gravity: d.f32,
  /** A velocity that carries it off, and how fast it takes it on, per second. */
  carry: d.vec4f,
  /** How fast the wind takes it face on and along its face, per second and metre a second. */
  sail: d.f32,
  drag: d.f32,
  /** How hard the air in a sewn piece pushes its layers apart, in metres per second squared. */
  puff: d.f32,
  firstPeg: d.u32,
  pegs: d.u32,
  /** 1 lays it out afresh. */
  fresh: d.u32,
  /** Metres between its pegs against the cloth between them. */
  slack: d.f32,
});

const Peg = d.struct({ position: d.vec3f, holds: d.f32, uv: d.vec2f });

const Hand = d.struct({
  at: d.vec3f,
  /** The piece it holds, or `NONE`. */
  piece: d.u32,
  /** The ray it reached along when it took hold. */
  eye: d.vec3f,
  toward: d.vec3f,
  walls: d.f32,
});

const Span = tgpu.bindGroupLayout({ span: { uniform: d.vec2u } });

export interface PegState {
  readonly position: d.v3f;
  holds: number;
}

export function createCloth(
  root: TgpuRoot,
  options: { pieces: readonly Piece[]; pattern: Pattern; wind: Wind },
) {
  const { pieces, pattern, wind } = options;
  const count = pattern.particles.length;
  const Points = d.arrayOf(d.vec4f, count);

  /** Position, and 0 in w for a particle a peg holds. */
  const position = root.createBuffer(Points).$usage('storage');
  const before = root.createMutable(Points);
  const speed = root.createBuffer(Points).$usage("storage");
  const normal = root.createBuffer(Points).$usage('storage');
  const air = root.createMutable(Points);
  const threads = root.createReadonly(
    d.arrayOf(Thread, count),
    pattern.particles.map((p) => ({
      uv: d.vec2f(...p.uv),
      piece: p.piece,
      peg: p.peg,
      beside: d.vec4u(...p.beside),
      side: p.side,
    })),
  );
  const joints = root.createReadonly(d.arrayOf(Joint, pattern.joints.length), [...pattern.joints]);
  const pairs = root.createReadonly(d.arrayOf(Joint, pattern.pairs.length), [...pattern.pairs]);
  const motions = root.createUniform(d.arrayOf(Motion, pieces.length));
  const pegs = root.createUniform(d.arrayOf(Peg, pattern.pegs));
  const hand = root.createUniform(Hand);
  const nearest = root.createMutable(d.atomic(d.u32), NONE);
  const held = root.createMutable(d.vec4f);

  const points = position.as('mutable');
  const normals = normal.as('mutable');
  const velocity = speed.as("mutable");
  const pegUvs = pieces.flatMap((piece) => piece.pegs.map(([u, v]) => d.vec2f(u, v)));

  /** Lays a piece out below its line in loose folds. */
  const lay = tgpu.computeFn({
    workgroupSize: [WORKGROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= count) {
      return;
    }
    const thread = Thread(threads.$[gid.x]);
    const motion = Motion(motions.$[thread.piece]);
    if (motion.fresh === 0) {
      return;
    }
    const uv = thread.uv;
    const fold = std.sin(uv.x * 9 + d.f32(thread.piece) * 1.7) * std.min(-uv.y, 0.5) * (0.12 - std.abs(thread.side) * 0.1);
    const at = motion.origin + d.vec3f(uv.x * motion.slack, uv.y, fold + thread.side * 0.012);
    points.$[gid.x] = d.vec4f(at, 1);
    before.$[gid.x] = d.vec4f(at, 1);
    velocity.$[gid.x] = d.vec4f();
    normals.$[gid.x] = d.vec4f(0, 0, 1, 0);
  });

  /** Feels the wind at each particle, and its share of its neighbours' speed. */
  const feel = tgpu.computeFn({
    workgroupSize: [WORKGROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= count) {
      return;
    }
    air.$[gid.x] = d.vec4f(wind.at(points.$[gid.x].xyz), 0);
  });

  const face = tgpu.computeFn({
    workgroupSize: [WORKGROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= count) {
      return;
    }
    const beside = d.vec4u(threads.$[gid.x].beside);
    const across = points.$[beside.y].xyz - points.$[beside.x].xyz;
    const up = points.$[beside.z].xyz - points.$[beside.w].xyz;
    const n = std.cross(across, up);
    normals.$[gid.x] = d.vec4f(n / std.max(std.length(n), 1e-9), 0);
  });

  const move = tgpu.computeFn({
    workgroupSize: [WORKGROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= count) {
      return;
    }
    const thread = Thread(threads.$[gid.x]);
    const motion = Motion(motions.$[thread.piece]);
    const here = points.$[gid.x].xyz;
    before.$[gid.x] = d.vec4f(here, 1);
    const n = normals.$[gid.x].xyz;

    let v = velocity.$[gid.x].xyz;
    v.y -= GRAVITY * motion.gravity * H;
    const rushing = air.$[gid.x].xyz - v;
    const facing = std.dot(rushing, n);
    // The push grows with the square of the wind, as a sail's does, and stays stable at any speed
    v += n * (facing * (1 - std.exp(-motion.sail * std.abs(facing) * H)));
    v += rushing * (1 - std.exp(-motion.drag * H));
    v += (motion.carry.xyz - v) * (1 - std.exp(-motion.carry.w * H));
    v += n * (thread.side * motion.puff * H);

    let at = here + v * H;
    let free = d.f32(1);
    if (thread.peg !== NONE) {
      const peg = Peg(pegs.$[thread.peg]);
      if (peg.holds > 0.5) {
        const goal = peg.position + d.vec3f(thread.uv - peg.uv, thread.side * 0.004);
        at = here + (goal - here) * 0.25;
        free = 0;
      }
    }
    points.$[gid.x] = d.vec4f(at, free);
  });

  /** Moves a joint's ends towards its rest length, one batch of joints that share no particle. */
  const join = tgpu.computeFn({
    workgroupSize: [WORKGROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const span = Span.$.span;
    if (gid.x >= span.y) {
      return;
    }
    const joint = Joint(joints.$[span.x + gid.x]);
    const a = d.vec4f(points.$[joint.a]);
    const b = d.vec4f(points.$[joint.b]);
    const apart = a.xyz - b.xyz;
    const long = std.max(std.length(apart), 1e-6);
    const mass = a.w + b.w;
    if (mass === 0) {
      return;
    }
    const push = apart * ((joint.rest - long) / (long * (mass + joint.give / (H * H))));
    points.$[joint.a] = d.vec4f(a.xyz + push * a.w, a.w);
    points.$[joint.b] = d.vec4f(b.xyz - push * b.w, b.w);
  });

  /** Sews the layers of a piece along its seams, and keeps them from passing through each other. */
  const sew = tgpu.computeFn({
    workgroupSize: [WORKGROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= pattern.pairs.length) {
      return;
    }
    const pair = Joint(pairs.$[gid.x]);
    const a = d.vec4f(points.$[pair.a]);
    const b = d.vec4f(points.$[pair.b]);
    const mass = a.w + b.w;
    if (mass === 0) {
      return;
    }
    const apart = a.xyz - b.xyz;
    const n = normals.$[pair.a].xyz + normals.$[pair.b].xyz;
    const out = n / std.max(std.length(n), 1e-6);
    let push = apart * (-1 / mass);
    if (pair.rest > 0) {
      push = out * (std.max(pair.rest - std.dot(apart, out), 0) / mass);
    }
    points.$[pair.a] = d.vec4f(a.xyz + push * a.w, a.w);
    points.$[pair.b] = d.vec4f(b.xyz - push * b.w, b.w);
  });

  /** Ends a substep: nothing hangs further from its pegs than its cloth is long. */
  const settle = tgpu.computeFn({
    workgroupSize: [WORKGROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= count) {
      return;
    }
    const thread = Thread(threads.$[gid.x]);
    const motion = Motion(motions.$[thread.piece]);
    const free = points.$[gid.x].w;
    let at = d.vec3f(points.$[gid.x].xyz);
    let from = d.vec3f(before.$[gid.x].xyz);
    let taut = d.vec3f();
    if (free > 0) {
      for (let i = d.u32(0); i < motion.pegs; i++) {
        const peg = Peg(pegs.$[motion.firstPeg + i]);
        if (peg.holds > 0.5) {
          const out = at - peg.position;
          const longest = std.length(thread.uv - peg.uv) * 1.012 + 0.004;
          const long = std.length(out);
          if (long > longest) {
            // Moves where it came from along with it, so being pulled back is no speed of its own
            const back = out * (longest / long - 1);
            at += back;
            from += back;
            taut = out / long;
          }
        }
      }
      if (hand.$.piece === thread.piece) {
        const off = thread.uv - held.$.xy;
        const grip = 1 - std.smoothstep(GRIP * 0.3, GRIP, std.length(off));
        const goal = hand.$.at + d.vec3f(off * 0.6, 0);
        // A hand that outruns the cloth pulls it along no faster than the cloth can follow
        const pull = goal - at;
        const far = std.length(pull);
        at += pull * (grip * 0.3 * std.min(1, 0.12 / std.max(far, 1e-5)));
      }
      at.x = std.clamp(at.x, -hand.$.walls, hand.$.walls + std.max(0, at.y - 3) * 9);
    }
    points.$[gid.x] = d.vec4f(at, free);

    let v = (at - from) / H;
    v -= taut * std.max(std.dot(v, taut), 0);
    const speed = std.length(v);
    v *= std.min(1, FASTEST / std.max(speed, 1e-5));
    velocity.$[gid.x] = d.vec4f(v, 0);
  });

  /** Takes the edge off speeds that differ from one thread to the next, as heavy cotton does. */
  const calm = tgpu.computeFn({
    workgroupSize: [WORKGROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= count) {
      return;
    }
    const beside = d.vec4u(threads.$[gid.x].beside);
    const around =
      velocity.$[beside.x].xyz +
      velocity.$[beside.y].xyz +
      velocity.$[beside.z].xyz +
      velocity.$[beside.w].xyz;
    const own = velocity.$[gid.x].xyz;
    velocity.$[gid.x] = d.vec4f(own + (around * 0.25 - own) * 0.35, 0);
  });

  const reach = tgpu.computeFn({
    workgroupSize: [WORKGROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= count) {
      return;
    }
    if (threads.$[gid.x].piece !== hand.$.piece) {
      return;
    }
    const from = points.$[gid.x].xyz - hand.$.eye;
    const along = std.dot(from, hand.$.toward);
    const off = std.length(from - hand.$.toward * along);
    const key = d.u32(std.min(off * 4000, 65534)) << 16;
    std.atomicMin(nearest.$, key | gid.x);
  });

  const grasp = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    const slot = std.atomicLoad(nearest.$) & 0xffff;
    if (slot < count) {
      held.$ = d.vec4f(threads.$[slot].uv, 0, 0);
    }
    std.atomicStore(nearest.$, NONE);
  });

  const blown = root.pipe(wind.inject());
  const make = (compute: typeof move) => root.createComputePipeline({ compute });
  const laying = make(lay);
  const feeling = blown.createComputePipeline({ compute: feel });
  const facing = make(face);
  const moving = make(move);
  const joining = make(join);
  const sewing = make(sew);
  const settling = make(settle);
  const calming = make(calm);
  const reaching = make(reach);
  const grasping = root.createComputePipeline({ compute: grasp });

  const batchOf = (range: Range) => ({
    group: root.createBindGroup(Span, {
      span: root.createBuffer(d.vec2u, d.vec2u(range.first, range.count)).$usage('uniform'),
    }),
    groups: Math.ceil(range.count / WORKGROUP),
  });
  const threading = pattern.threads.map(batchOf);
  // Shear and bends hold less than threads do, so each substep takes one direction of each
  const half = (ranges: readonly Range[], turn: number) =>
    ranges.filter((_, i) => i >> 1 === turn).map(batchOf);
  const turns = [0, 1].map((turn) => [
    ...half(pattern.shears, turn),
    ...half(pattern.bends, turn),
  ]);

  const groups = Math.ceil(count / WORKGROUP);
  const pairGroups = Math.ceil(pattern.pairs.length / WORKGROUP);
  const run = (pass: TgpuComputePass, pipeline: typeof moving, times = groups) => {
    pipeline.with(pass).dispatchWorkgroups(times);
  };
  const solve = (pass: TgpuComputePass, batches: ReturnType<typeof batchOf>[]) => {
    for (const batch of batches) {
      pass.setBindGroup(Span, batch.group);
      pass.dispatchWorkgroups(batch.groups);
    }
  };

  return {
    count,
    motions,
    hand,
    /** Read-only members for vertex stages. */
    points: position.as('readonly'),
    normals: normal.as('readonly'),
    speeds: speed.as("readonly"),
    threads,

    writePegs(states: readonly PegState[]) {
      pegs.write(
        states.map(({ position: at, holds }, i) => ({ position: at, holds, uv: pegUvs[i]! })),
      );
    },
    /** Lays out the pieces whose motion is `fresh`. */
    lay(pass: TgpuComputePass) {
      run(pass, laying);
      run(pass, facing);
    },
    /** Takes the particle nearest the hand's ray. */
    grasp(pass: TgpuComputePass) {
      run(pass, reaching);
      run(pass, grasping, 1);
    },
    step(pass: TgpuComputePass) {
      run(pass, feeling);
      for (let i = 0; i < SUBSTEPS; i++) {
        run(pass, moving);
        pass.setPipeline(joining);
        solve(pass, turns[i % 2]!);
        solve(pass, threading);
        run(pass, sewing, pairGroups);
        run(pass, settling);
      }
      run(pass, calming);
      run(pass, facing);
    },
  };
}

export type Cloth = ReturnType<typeof createCloth>;
