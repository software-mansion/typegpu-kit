/**
 * Every piece of washing as one XPBD cloth on the GPU: particles joined by threads, shear and
 * bends, solved batch by batch over small substeps, blown by the wind and held by pegs or a hand.
 */

import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import type { Wind } from './wind.ts';
import { NONE, type Pattern, type Range } from './tailor.ts';
import type { Piece } from './pieces.ts';
import { createGrip } from './grip.ts';
import { Joint, Motion, Peg, Knot } from './records.ts';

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
/** How fast a piece carried off by the wind opens, per second. */
const SPREAD = 4;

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
  const count = pattern.knots.length;
  const Points = d.arrayOf(d.vec4f, count);

  /** Position, and 0 in w for a particle a peg holds. */
  const position = root.createBuffer(Points).$usage('storage');
  const before = root.createMutable(Points);
  const speed = root.createBuffer(Points).$usage('storage');
  const normal = root.createBuffer(Points).$usage('storage');
  /** The wind at each particle, and at the end of a step its calmed speed. */
  const air = root.createMutable(Points);
  const knots = root.createReadonly(
    d.arrayOf(Knot, count),
    pattern.knots.map((p) => ({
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

  const points = position.as('mutable');
  const normals = normal.as('mutable');
  const velocity = speed.as('mutable');
  /** The middle of each piece, which one that flies spreads out from. */
  const middles = root.createMutable(d.arrayOf(d.vec4f, pieces.length));
  const holding = createGrip(root, { count, points, knots });
  const { hand, held } = holding;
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
    const knot = Knot(knots.$[gid.x]);
    const motion = Motion(motions.$[knot.piece]);
    if (motion.fresh === 0) {
      return;
    }
    const uv = knot.uv;
    const fold =
      std.sin(uv.x * 9 + d.f32(knot.piece) * 1.7) *
      std.min(-uv.y, 0.5) *
      (0.12 - std.abs(knot.side) * 0.1);
    const at = motion.origin + d.vec3f(uv.x * motion.slack, uv.y, fold + knot.side * 0.012);
    points.$[gid.x] = d.vec4f(at, 1);
    before.$[gid.x] = d.vec4f(at, 1);
    velocity.$[gid.x] = d.vec4f();
    normals.$[gid.x] = d.vec4f(0, 0, 1, 0);
  });

  /** Feels the wind at each particle. */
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
    const beside = d.vec4u(knots.$[gid.x].beside);
    const across = points.$[beside.y].xyz - points.$[beside.x].xyz;
    const up = points.$[beside.z].xyz - points.$[beside.w].xyz;
    const n = std.cross(across, up);
    normals.$[gid.x] = d.vec4f(n / std.max(std.length(n), 1e-9), 0);
  });

  const gather = tgpu.computeFn({
    workgroupSize: [16],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x < pieces.length) {
      middles.$[gid.x] = d.vec4f(points.$[motions.$[gid.x].middle]);
    }
  });

  const move = tgpu.computeFn({
    workgroupSize: [WORKGROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= count) {
      return;
    }
    const knot = Knot(knots.$[gid.x]);
    const motion = Motion(motions.$[knot.piece]);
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
    // The wind that takes a piece spreads it, so its message flies along rather than balls up
    const off = knot.uv - knots.$[motion.middle].uv;
    const lies = motion.right * off.x + motion.up * off.y;
    const spread = (lies - (here - middles.$[knot.piece].xyz)) * SPREAD;
    v += (motion.carry.xyz + spread - v) * (1 - std.exp(-motion.carry.w * H));
    v += n * (knot.side * motion.puff * H);
    const worn = motion.origin + d.vec3f(knot.uv, 0) - here;
    v += d.vec3f(worn.x, std.min(worn.y, 0), worn.z * 0.2) * (motion.shape * H);

    let at = here + v * H;
    let free = d.f32(1);
    if (knot.peg !== NONE) {
      const peg = Peg(pegs.$[knot.peg]);
      if (peg.holds > 0.5) {
        const goal = peg.position + d.vec3f(knot.uv - peg.uv, knot.side * 0.004);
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
    let out = n / std.max(std.length(n), 1e-6);
    const motion = Motion(motions.$[knots.$[pair.a].piece]);
    if (motion.shape > 0) {
      // A hem that folded over as it hangs comes undone: its front is the side facing the street
      const front = std.cross(motion.right, motion.up);
      out = std.normalize(out + front * 1.3);
    }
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
    const knot = Knot(knots.$[gid.x]);
    const motion = Motion(motions.$[knot.piece]);
    const free = points.$[gid.x].w;
    let at = d.vec3f(points.$[gid.x].xyz);
    let from = d.vec3f(before.$[gid.x].xyz);
    let taut = d.vec3f();
    if (free > 0) {
      for (let i = d.u32(0); i < motion.pegs; i++) {
        const peg = Peg(pegs.$[motion.firstPeg + i]);
        if (peg.holds > 0.5) {
          const out = at - peg.position;
          const longest = std.length(knot.uv - peg.uv) * 1.012 + 0.004;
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
      if (hand.$.piece === knot.piece) {
        const off = knot.uv - held.$.xy;
        const grip = 1 - std.smoothstep(GRIP * 0.3, GRIP, std.length(off));
        const goal = hand.$.at + d.vec3f(off * 0.6, 0);
        // A hand that outruns the cloth pulls it along no faster than the cloth can follow
        const pull = goal - at;
        const far = std.length(pull);
        at += pull * (grip * 0.3 * std.min(1, 0.12 / std.max(far, 1e-5)));
      }
      // Over the roofs there are no walls, nor in a window that washing passes through
      const past = std.max(0, at.y - 3) * 9 + motion.indoors * 9;
      at.x = std.clamp(at.x, -hand.$.walls - past, hand.$.walls + past);
    }
    points.$[gid.x] = d.vec4f(at, free);

    let v = (at - from) / H;
    v -= taut * std.max(std.dot(v, taut), 0);
    const pace = std.length(v);
    v *= std.min(1, FASTEST / std.max(pace, 1e-5));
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
    const beside = d.vec4u(knots.$[gid.x].beside);
    const around =
      velocity.$[beside.x].xyz +
      velocity.$[beside.y].xyz +
      velocity.$[beside.z].xyz +
      velocity.$[beside.w].xyz;
    const own = velocity.$[gid.x].xyz;
    air.$[gid.x] = d.vec4f(own + (around * 0.25 - own) * 0.35, 0);
  });

  /** Keeps the calmed speeds, which `calm` leaves beside those it reads. */
  const keep = tgpu.computeFn({
    workgroupSize: [WORKGROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x < count) {
      velocity.$[gid.x] = d.vec4f(air.$[gid.x]);
    }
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
  const keeping = make(keep);
  const gathering = root.createComputePipeline({ compute: gather });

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
  const turns = [0, 1].map((turn) => [...half(pattern.shears, turn), ...half(pattern.bends, turn)]);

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

  let steps = 0;

  return {
    count,
    motions,
    hand,
    /** Read-only members for vertex stages. */
    points: position.as('readonly'),
    normals: normal.as('readonly'),
    speeds: speed.as('readonly'),
    knots,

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
    grasp: holding.grasp,
    step(pass: TgpuComputePass) {
      run(pass, feeling);
      run(pass, gathering, 1);
      for (let i = 0; i < SUBSTEPS; i++) {
        run(pass, moving);
        pass.setPipeline(joining);
        solve(pass, turns[(i + steps) % 2]!);
        solve(pass, threading);
        run(pass, sewing, pairGroups);
        run(pass, settling);
      }
      steps++;
      run(pass, calming);
      run(pass, keeping);
      run(pass, facing);
    },
  };
}

export type Cloth = ReturnType<typeof createCloth>;
