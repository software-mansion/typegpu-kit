// The bed sheet: a grid of points solved with extended position-based dynamics (XPBD) in small
// substeps, its constraints coloured into batches whose pairs share no point

import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { DRAWN, FACE, HEAD, HOUSE, POINTS, SHEET, SIDE } from './layout.ts';
import { Cone, CONES, overHouse, Scenery, sceneryAt } from './solids.ts';

const { columns: COLUMNS, rows: ROWS, gap: GAP } = SHEET;
const ROOF = HOUSE.roof[0];

/** Seconds per fixed step, the substeps of each, and the most steps a frame runs. */
export const STEP = 1 / 120;
const SUBSTEPS = 8;
export const MOST_STEPS = 4;
const DT = STEP / SUBSTEPS;

const GRAVITY = 24;
/** Share of the speed across the cloth that the air takes, per second, and along it. */
const AIR = { across: 5, along: 0.25 };
/** The fastest a point moves, in units a second, so a wild drag stays inside what cones catch. */
const FASTEST = 60;
/** How far the cloth keeps from what it touches. */
const SKIN = 0.03;
/** Grip on the scenery: the share of the depth pushed that slides back. */
const GRIP = 0.5;
/** How far out of the phone the house ends, and how fast a sheet called back slides there. */
const CLEAR = 2.22;
const SLIDE = 0.012;
/** Radius of the U the fold hangs in, and half the length of cloth round it. */
const FOLD = { radius: 0.075, half: 0.125 };
/** Material radius that sticks to the top of the head, and that a finger pinches. */
const CAP = 1.45;
const PINCH = 0.34;
/** How near a ray must pass to a point for a finger to take hold of it. */
const REACH = 0.2;
/** Steps of depth a picked point is told apart by, per unit. */
const DEPTH_STEPS = 1000;

/** Distance two layers of the sheet keep, and the hash that finds them. */
const THICK = 0.04;
const CELL = 0.05;
const BUCKETS = 1 << 16;
const EMPTY = 0xffffffff;
/** The most neighbours a point looks at in one cell. */
const LONGEST = 24;

/** What holds and pushes the sheet at one instant. Strengths run from 0 for none to 1. */
export const Pose = d.struct({
  cones: d.arrayOf(Cone, CONES),
  /** Top of the head, and how strongly the sheet sticks to it. */
  crown: d.vec4f,
  /** The way to the body's right as we see it, and how far it turned in the step, in radians. */
  right: d.vec4f,
  /** Where the middle of the fold hangs, and how strongly. */
  rail: d.vec4f,
  /** How far the fold's ends lag below its middle, the material row it hangs by, how firmly the
   * back is tucked behind, and its width as a share of the sheet's. */
  fold: d.vec4f,
  /** The finger, and how strongly it pulls. */
  hold: d.vec4f,
  /** The air's own speed, and the body's grip on the cloth. */
  wind: d.vec4f,
});
export type PoseInput = d.InferInput<typeof Pose>;

const Substep = d.struct({ step: d.u32, start: d.f32, end: d.f32 });
const Batch = d.struct({
  /** Grid offsets of a pair's two points from its base. */
  first: d.vec2u,
  second: d.vec2u,
  /** 1 to alternate batches down the rows, 0 across the columns. */
  axis: d.u32,
  stride: d.u32,
  colour: d.u32,
  /** 1 to only pull a pair together, 0 to push it apart too. */
  slack: d.u32,
  rest: d.f32,
  /** Compliance over the substep squared. */
  softness: d.f32,
});
const Ray = d.struct({ origin: d.vec3f, direction: d.vec3f });

const At = tgpu.bindGroupLayout({ sub: { uniform: Substep } }).$name('substep');
const Pairs = tgpu.bindGroupLayout({ batch: { uniform: Batch } }).$name('batch');

/** Material coordinates of a point: across from the middle, and up from the fold. */
export const materialOf = (index: number) => {
  'use gpu';
  return d.vec2f(
    d.f32(index % COLUMNS) * GAP - SIDE,
    d.f32(std.intdiv(index, COLUMNS)) * GAP + SHEET.low,
  );
};

/** The point of the drawn grid that lies on a point of the solver's. */
const drawnAt = (index: number) => {
  'use gpu';
  return std.intdiv(index, COLUMNS) * 2 * DRAWN.columns + (index % COLUMNS) * 2;
};

/** Weights of a uniform cubic B-spline's four points, a share t past the second, and their slopes. */
const weightsAt = (t: number) => {
  'use gpu';
  const s = 1 - t;
  return d.vec4f(s * s * s, 4 - 3 * t * t * (1 + s), 4 - 3 * s * s * (1 + t), t * t * t) / 6;
};
const slopesAt = (t: number) => {
  'use gpu';
  const s = 1 - t;
  return d.vec4f(-s * s, t * (3 * t - 4), s * (4 - 3 * s), t * t) * 0.5;
};

/** The batches of a substep, long reaches first and the threads themselves last. */
function batches(bend: number): d.InferInput<typeof Batch>[] {
  const list: d.InferInput<typeof Batch>[] = [];
  const along = (stride: number, slack: number, softness: number) => {
    for (const axis of [0, 1]) {
      for (const colour of [0, 1]) {
        list.push({
          first: [0, 0],
          second: axis === 0 ? [stride, 0] : [0, stride],
          axis,
          stride,
          colour,
          slack,
          rest: stride * GAP,
          softness,
        });
      }
    }
  };
  along(16, 1, 0);
  along(4, 1, 0);
  along(2, 0, bend);
  for (const flip of [0, 1]) {
    for (const colour of [0, 1]) {
      list.push({
        first: [flip, 0],
        second: [1 - flip, 1],
        axis: 0,
        stride: 1,
        colour,
        slack: 0,
        rest: Math.SQRT2 * GAP,
        softness: 6,
      });
    }
  }
  along(1, 0, 0);
  return list;
}

const cellOf = (p: d.v3f) => {
  'use gpu';
  return d.vec3i(std.floor(p / CELL));
};

export interface ClothOptions {
  readonly place: d.InferInput<typeof Scenery>;
  /** How stiff the cotton is to bend, from 0 for silk to 1 for starch. */
  readonly starch: number;
}

const softnessOf = (starch: number) => 60 * (1 - starch) ** 2 + 1.5;

/** Simulates the sheet. Step it with the poses of the frame's steps, then read `position`. */
export function createCloth(root: TgpuRoot, options: ClothOptions) {
  const Points = d.arrayOf(d.vec4f, POINTS);
  const Surface = d.arrayOf(d.vec4f, DRAWN.columns * DRAWN.rows);
  const position = root.createBuffer(Surface).$usage('storage').$name('sheet drawn');
  const normal = root.createBuffer(Surface).$usage('storage').$name('sheet normal');
  const drawn = position.as('mutable');
  const at = root.createMutable(Points).$name('sheet position');
  const facing = normal.as('mutable');
  const before = root.createMutable(Points).$name('sheet before');
  const speed = root.createMutable(Points).$name('sheet speed');
  const shove = root.createMutable(Points).$name('sheet shove');

  const poses = root.createUniform(d.arrayOf(Pose, MOST_STEPS + 1));
  const place = root.createUniform(Scenery, options.place);
  const ray = root.createUniform(Ray);
  const nearest = root.createMutable(d.atomic(d.u32), EMPTY);
  /** Material place the finger holds, and 1 while it holds one. */
  const held = root.createMutable(d.vec4f);

  const heads = root.createMutable(d.arrayOf(d.atomic(d.u32), BUCKETS)).$name('sheet cells');
  const following = root.createMutable(d.arrayOf(d.u32, POINTS)).$name('sheet cell links');

  const eachPoint = tgpu.computeFn({
    workgroupSize: [64],
    in: { gid: d.builtin.globalInvocationId },
  });

  /** Lays the sheet over its fold, hanging still. */
  const lay = eachPoint(({ gid }) => {
    'use gpu';
    if (gid.x >= POINTS) return;
    const m = materialOf(gid.x);
    const rail = poses.$[0].rail;
    const ripple = std.sin(m.x * 5.3) * 0.05 + std.sin(m.x * 11.7 + 1) * 0.02;
    const side = std.select(d.f32(1), d.f32(-1), m.y > 0);
    const p = d.vec3f(
      m.x * 0.965,
      rail.y - std.abs(m.y),
      rail.z + side * FOLD.radius + ripple * std.saturate(std.abs(m.y) * 2),
    );
    at.$[gid.x] = d.vec4f(p, 1);
    before.$[gid.x] = d.vec4f(p, 1);
    speed.$[gid.x] = d.vec4f();
    facing.$[drawnAt(gid.x)] = d.vec4f(0, 0, side, 0);
  });

  /** Moves every point by its speed, then pulls those that something holds towards it. */
  const predict = eachPoint(({ gid }) => {
    'use gpu';
    if (gid.x >= POINTS) return;
    const step = At.$.sub.step;
    const t = At.$.sub.end;
    const m = materialOf(gid.x);
    const old = poses.$[step];
    const now = poses.$[step + 1];
    const p = at.$[gid.x].xyz;
    let v = speed.$[gid.x].xyz;

    const fold = std.mix(old.fold, now.fold, t);
    const wind = std.mix(old.wind.xyz, now.wind.xyz, t);
    const n = facing.$[drawnAt(gid.x)].xyz;
    const slip = v - wind;
    const across = n * std.dot(n, slip);
    v -= across * (AIR.across * DT) + (slip - across) * (AIR.along * DT);
    // Tucks the back behind the front
    const tucked = std.select(d.f32(0.35), d.f32(-1), m.y > fold.y);
    v += d.vec3f(0, -GRAVITY, tucked * fold.z) * DT;
    const fast = std.length(v);
    v *= std.min(1, FASTEST / std.max(fast, 1e-3));

    before.$[gid.x] = d.vec4f(p, 1);
    let next = p + v * DT;

    const rail = std.mix(old.rail, now.rail, t);
    const over = m.y - fold.y;
    if (rail.w > 0 && std.abs(over) < FOLD.half) {
      const turn = over / FOLD.radius;
      const lag = std.smoothstep(0.05, 1, std.abs(m.x) / SIDE) * fold.x;
      const target = d.vec3f(
        rail.x + m.x * fold.w,
        rail.y - lag - FOLD.radius * (1 - std.cos(turn)),
        rail.z - FOLD.radius * std.sin(turn) - lag * 0.15,
      );
      // Over a roof only the middle is held, and the rest falls round it
      const middle = std.smoothstep(ROOF, ROOF * 0.7, std.abs(m.x));
      const grip = std.select(d.f32(1), middle, fold.z === 0);
      next += (target - next) * (rail.w * rail.w * 0.5 * grip);
    }

    const crown = std.mix(old.crown, now.crown, t);
    const cap = m - d.vec2f(0, FACE.crown);
    const out = std.length(cap);
    if (crown.w > 0 && out < CAP) {
      // Laid over the head like a cap, so that the face keeps its place on the front
      const right = std.normalize(std.mix(old.right.xyz, now.right.xyz, t));
      const back = d.vec3f(right.z, 0, -right.x);
      const angle = out / HEAD;
      const toward = (right * cap.x + back * cap.y) / std.max(out, 1e-4);
      const target =
        crown.xyz + (toward * std.sin(angle) + d.vec3f(0, std.cos(angle) - 1, 0)) * (HEAD + SKIN);
      const grip = crown.w * (1 - std.smoothstep(0.3, 1, out / CAP));
      // It slides round the head, never through it
      let pull = target - next;
      const outward = std.normalize(next - crown.xyz + d.vec3f(0, HEAD + SKIN, 0));
      pull -= outward * std.min(std.dot(pull, outward), 0);
      pull *= std.min(1, 0.4 / std.max(std.length(pull), 1e-4));
      next += pull * (grip * 0.05);
    }

    const hold = std.mix(old.hold, now.hold, t);
    const pinch = held.$;
    const off = std.distance(m, pinch.xy);
    if (hold.w * pinch.w > 0 && off < PINCH) {
      const grip = std.smoothstep(PINCH, 0.08, off) * hold.w;
      next += (hold.xyz - next) * (grip * 0.16);
    }

    at.$[gid.x] = d.vec4f(next, 1);
  });

  /** Solves one batch of distance constraints. */
  const solve = tgpu.computeFn({
    workgroupSize: [8, 8],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const batch = Pairs.$.batch;
    const lane = std.select(gid.x, gid.y, batch.axis === 1);
    const other = std.select(gid.y, gid.x, batch.axis === 1);
    const along =
      (std.intdiv(lane, batch.stride) * 2 + batch.colour) * batch.stride + (lane % batch.stride);
    const base = std.select(d.vec2u(along, other), d.vec2u(other, along), batch.axis === 1);
    const corner = base + std.max(batch.first, batch.second);
    if (corner.x >= COLUMNS || corner.y >= ROWS) return;

    const a = (base.y + batch.first.y) * COLUMNS + base.x + batch.first.x;
    const b = (base.y + batch.second.y) * COLUMNS + base.x + batch.second.x;
    const pa = at.$[a].xyz;
    const pb = at.$[b].xyz;
    const apart = pb - pa;
    const length = std.length(apart);
    const stretch = length - batch.rest;
    if (length < 1e-6 || (batch.slack === 1 && stretch < 0)) return;

    const push = apart * (stretch / (length * (2 + batch.softness)));
    at.$[a] = d.vec4f(pa + push, 1);
    at.$[b] = d.vec4f(pb - push, 1);
  });

  const slopeAt = (p: d.v3f, housed: boolean) => {
    'use gpu';
    const k = d.vec2f(1, -1);
    const e = d.f32(0.01);
    const scene = place.$;
    return std.normalize(
      k.xyy * sceneryAt(p + k.xyy * e, scene, housed) +
        k.yyx * sceneryAt(p + k.yyx * e, scene, housed) +
        k.yxy * sceneryAt(p + k.yxy * e, scene, housed) +
        k.xxx * sceneryAt(p + k.xxx * e, scene, housed),
    );
  };

  /** Pushes points out of the body and the scenery with friction, and takes their new speed. */
  const settle = eachPoint(({ gid }) => {
    'use gpu';
    if (gid.x >= POINTS) return;
    const step = At.$.sub.step;
    const to = At.$.sub.end;
    const share = to - At.$.sub.start;
    const start = before.$[gid.x].xyz;
    let p = at.$[gid.x].xyz;

    for (let k = 0; k < CONES; k++) {
      const old = poses.$[step].cones[k];
      const now = poses.$[step + 1].cones[k];
      const spin = poses.$[step + 1].right.w;
      const grip = poses.$[step + 1].wind.w;
      const a = std.mix(old.a, now.a, to);
      const b = std.mix(old.b, now.b, to);
      if (a.w <= 0.01) continue;
      const axis = b.xyz - a.xyz;
      const s = std.saturate(std.dot(p - a.xyz, axis) / std.max(std.dot(axis, axis), 1e-6));
      const heart = a.xyz + axis * s;
      const out = p - heart;
      const distance = std.length(out);
      const depth = std.mix(a.w, b.w, s) + SKIN - distance;
      if (depth <= 0) continue;
      const n = out / std.max(distance, 1e-4);
      p += n * depth;
      // The skin moves with the body, and drags the cloth along
      const moved =
        std.mix(now.a.xyz - old.a.xyz, now.b.xyz - old.b.xyz, s) * share +
        std.cross(d.vec3f(0, spin, 0), out) * share;
      const slid = p - start - moved;
      const sideways = slid - n * std.dot(slid, n);
      const far = std.max(std.length(sideways), 1e-6);
      p -= sideways * std.min(1, (grip * (depth + 0.03 * far)) / far);
    }

    // A sheet called back to its fold slides off the front of the house, never round it
    const housed = poses.$[step + 1].fold.z === 0;
    if (!housed && p.z < CLEAR && overHouse(p, place.$)) p.z += std.min(CLEAR - p.z, SLIDE);
    const depth = SKIN - sceneryAt(p, place.$, housed);
    if (depth > 0) {
      const n = slopeAt(p, housed);
      p += n * std.min(depth, 0.12);
      const slid = p - start;
      const sideways = slid - n * std.dot(slid, n);
      const far = std.max(std.length(sideways), 1e-6);
      p -= sideways * std.min(1, (GRIP * depth) / far + 0.01);
    }

    at.$[gid.x] = d.vec4f(p, 1);
    speed.$[gid.x] = d.vec4f((p - start) / DT, 0);
  });

  const bucketOf = (cell: d.v3i) => {
    'use gpu';
    const mixed = (cell.x * 73856093) ^ (cell.y * 19349663) ^ (cell.z * 83492791);
    return d.u32(mixed) & (BUCKETS - 1);
  };

  const sweep = eachPoint(({ gid }) => {
    'use gpu';
    if (gid.x >= BUCKETS) return;
    std.atomicStore(heads.$[gid.x], EMPTY);
  });
  const link = eachPoint(({ gid }) => {
    'use gpu';
    if (gid.x >= POINTS) return;
    const bucket = bucketOf(cellOf(at.$[gid.x].xyz));
    following.$[gid.x] = std.atomicExchange(heads.$[bucket], gid.x);
  });

  /** Measures how far each point must move to leave the other layers of the sheet. */
  const part = eachPoint(({ gid }) => {
    'use gpu';
    if (gid.x >= POINTS) return;
    const p = at.$[gid.x].xyz;
    const m = materialOf(gid.x);
    const home = cellOf(p);
    let push = d.vec3f();
    let touching = d.f32(0);
    for (let c = 0; c < 27; c++) {
      const offset = d.vec3i(c % 3, std.intdiv(c, 3) % 3, std.intdiv(c, 9)) - 1;
      let other = std.atomicLoad(heads.$[bucketOf(home + offset)]);
      for (let k = 0; k < LONGEST; k++) {
        if (other === EMPTY) break;
        const away = p - at.$[other].xyz;
        const distance = std.length(away);
        const woven = std.distance(m, materialOf(other));
        if (distance < THICK && distance > 1e-5 && woven > THICK * 2.5) {
          push += away * ((THICK - distance) / distance);
          touching += 1;
        }
        other = following.$[other];
      }
    }
    shove.$[gid.x] = d.vec4f((push * 0.5) / std.max(touching * 0.6, 1), touching);
  });
  const parted = eachPoint(({ gid }) => {
    'use gpu';
    if (gid.x >= POINTS) return;
    const push = shove.$[gid.x];
    if (push.w === 0) return;
    at.$[gid.x] += d.vec4f(push.xyz, 0);
    // Layers that touch rub, and slow each other
    speed.$[gid.x] *= 0.985;
  });

  /** A point of the solver's grid, which goes on straight past the hems. */
  const pointAt = (column: number, row: number) => {
    'use gpu';
    const c = std.clamp(column, 0, COLUMNS - 1);
    const r = std.clamp(row, 0, ROWS - 1);
    const p = at.$[r * COLUMNS + c].xyz;
    if (c === column && r === row) return d.vec3f(p);
    return p * 2 - at.$[(2 * r - row) * COLUMNS + 2 * c - column].xyz;
  };

  /**
   * Draws a cubic spline surface through the sheet, which also irons out ripples of a single
   * thread, and takes its normals in xyz, with how deep in a fold each point lies in w.
   */
  const iron = eachPoint(({ gid }) => {
    'use gpu';
    if (gid.x >= DRAWN.columns * DRAWN.rows) return;
    const fine = d.vec2i(d.i32(gid.x % DRAWN.columns), d.i32(std.intdiv(gid.x, DRAWN.columns)));
    const base = d.vec2i(fine.x >> 1, fine.y >> 1);
    const share = d.vec2f(fine - base * 2) * 0.5;
    const wx = weightsAt(share.x);
    const wy = weightsAt(share.y);
    const sx = slopesAt(share.x);
    const sy = slopesAt(share.y);
    let p = d.vec3f();
    let across = d.vec3f();
    let along = d.vec3f();
    for (let j = 0; j < 4; j++) {
      for (let i = 0; i < 4; i++) {
        const q = pointAt(base.x + i - 1, base.y + j - 1);
        p += q * (wx[i] * wy[j]);
        across += q * (sx[i] * wy[j]);
        along += q * (wx[i] * sy[j]);
      }
    }
    const n = std.cross(across, along);
    const unit = n / std.max(std.length(n), 1e-7);
    const far = 4;
    const ring =
      pointAt(std.max(base.x - far, 0), base.y) +
      pointAt(std.min(base.x + far, COLUMNS - 1), base.y) +
      pointAt(base.x, std.max(base.y - far, 0)) +
      pointAt(base.x, std.min(base.y + far, ROWS - 1));
    const hollow = std.dot(ring * 0.25 - p, unit) / (GAP * d.f32(far));
    drawn.$[gid.x] = d.vec4f(p, 1);
    facing.$[gid.x] = d.vec4f(unit, hollow);
  });

  /** Finds the point nearest the eye that a finger's ray passes. */
  const feel = eachPoint(({ gid }) => {
    'use gpu';
    if (gid.x >= POINTS) return;
    const from = at.$[gid.x].xyz - ray.$.origin;
    const depth = std.dot(from, ray.$.direction);
    if (depth <= 0 || std.length(from - ray.$.direction * depth) > REACH) return;
    std.atomicMin(nearest.$, (d.u32(depth * DEPTH_STEPS) << 15) | gid.x);
  });
  const take = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    const found = std.atomicExchange(nearest.$, EMPTY);
    held.$ = d.vec4f(
      materialOf(found & 0x7fff),
      0,
      std.select(d.f32(1), d.f32(0), found === EMPTY),
    );
  });

  const kernel = (compute: typeof lay) => root.createComputePipeline({ compute });
  const kernels = {
    lay: kernel(lay),
    predict: kernel(predict),
    solve: root.createComputePipeline({ compute: solve }),
    settle: kernel(settle),
    sweep: kernel(sweep),
    link: kernel(link),
    part: kernel(part),
    parted: kernel(parted),
    iron: kernel(iron),
    feel: kernel(feel),
    take: root.createComputePipeline({ compute: take }),
  };

  const substeps = Array.from({ length: MOST_STEPS * SUBSTEPS }, (_, i) =>
    root.createBindGroup(At, {
      sub: root.createUniform(Substep, {
        step: Math.floor(i / SUBSTEPS),
        start: (i % SUBSTEPS) / SUBSTEPS,
        end: ((i % SUBSTEPS) + 1) / SUBSTEPS,
      }),
    }),
  );
  const solves = batches(softnessOf(options.starch)).map((batch) => {
    const uniform = root.createUniform(Batch, batch);
    const lanes = (count: number) => Math.ceil(count / (2 * batch.stride)) * batch.stride;
    const threads = batch.axis === 0 ? [lanes(COLUMNS), ROWS] : [COLUMNS, lanes(ROWS)];
    return {
      batch,
      uniform,
      group: root.createBindGroup(Pairs, { batch: uniform }),
      size: threads.map((count) => Math.ceil(count / 8)) as [number, number],
    };
  });

  const run = (pass: TgpuComputePass, name: keyof typeof kernels, count = POINTS) => {
    pass.setPipeline(kernels[name]);
    pass.dispatchWorkgroups(Math.ceil(count / 64));
  };

  return {
    /** The drawn grid's points, and their normals with how deep in a fold each lies. */
    position,
    normal,
    /** The scenery the sheet touches. */
    place,

    /** Lays the sheet over the fold of `pose`, hanging still. */
    lay(pass: TgpuComputePass, pose: PoseInput) {
      poses.patch({ 0: pose });
      run(pass, 'lay');
      run(pass, 'iron', DRAWN.columns * DRAWN.rows);
    },

    /** Sets how stiff the cotton is, from 0 to 1. */
    starch(value: number) {
      for (const { batch, uniform } of solves) {
        if (batch.stride === 2) uniform.patch({ softness: softnessOf(value) });
      }
    },

    /** Lets a finger take hold where a ray meets the sheet, if it does. */
    grab(pass: TgpuComputePass, origin: ArrayLike<number>, direction: ArrayLike<number>) {
      ray.write({
        origin: [origin[0], origin[1], origin[2]],
        direction: [direction[0], direction[1], direction[2]],
      });
      run(pass, 'feel');
      run(pass, 'take', 1);
    },

    /** Runs a step between each pose and the next, and takes the normals. */
    step(pass: TgpuComputePass, between: readonly PoseInput[]) {
      poses.write([...between, ...Array(MOST_STEPS + 1 - between.length).fill(between.at(-1))]);
      for (let i = 0; i < (between.length - 1) * SUBSTEPS; i++) {
        pass.setBindGroup(At, substeps[i]);
        run(pass, 'predict');
        pass.setPipeline(kernels.solve);
        for (const { group, size } of solves) {
          pass.setBindGroup(Pairs, group);
          pass.dispatchWorkgroups(...size);
        }
        run(pass, 'settle');
        if (i % SUBSTEPS !== SUBSTEPS - 1) continue;
        run(pass, 'sweep', BUCKETS);
        run(pass, 'link');
        run(pass, 'part');
        run(pass, 'parted');
        run(pass, 'iron', DRAWN.columns * DRAWN.rows);
      }
    },
  };
}

export type Cloth = ReturnType<typeof createCloth>;
