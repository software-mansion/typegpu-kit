// The cloth: extended position-based dynamics over a sewn garment, with friction on the body and
// the floor, against itself, and held by the pointer or by nobody's hand

import { grid } from '@typegpu/kit';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import type { Limbs } from './limbs.ts';
import { THREAD, type Pattern } from './pattern.ts';

const WORKGROUP = 64;
/** Metres kept between two layers of cloth. */
const LAYER = 0.011;
const GRAVITY = 9.81;
/** No point moves faster, in metres a second, however wild the drag. */
const FASTEST = 9;
/** Metres round the point grabbed that come along. */
const HANDFUL = 0.075;
/** Bits of a candidate's rank that name its point. */
const POINT_BITS = 15;
const POINT_MASK = 0x7fff;

/** What a cloth is made of: how it hangs, folds and slides. */
export const Fabric = d
  .struct({
    /** Give of the threads, of the weave on the slant and of a fold, in metres a newton. */
    stretch: d.f32,
    shear: d.f32,
    fold: d.f32,
    /** Share of its speed across the cloth that the air takes, a second. */
    air: d.f32,
    /** Speed lost inside the cloth, a second. */
    damping: d.f32,
    friction: d.f32,
  })
  .$name('Fabric');

/** What a garment is told each frame. */
export const Orders = d
  .struct({
    /** The size's girth and length over the cut's. */
    size: d.vec2f,
    /** How firmly every point follows the body it was fitted on, and how firmly held ones do. */
    follow: d.f32,
    hold: d.f32,
    /** Where the fitting stands off the body while the garment comes or goes. */
    offset: d.vec3f,
    /** How far the body fills the garment: 0 for nobody at all. */
    filled: d.f32,
    /** The air's own speed. */
    wind: d.vec3f,
    /** How firmly the handful follows the pointer. */
    grip: d.f32,
    /** The pointer's ray, and how far along it the handful goes, or 0 for as far as it was taken. */
    eye: d.vec3f,
    reach: d.f32,
    along: d.vec3f,
    /** How far the wearer has pulled the handful back to `home`. */
    tug: d.f32,
    home: d.vec3f,
    time: d.f32,
  })
  .$name('Orders');

export const Rest = d
  .struct({
    /** Place in the fitting pose, and metres kept from the body. */
    worn: d.vec4f,
    weights: d.vec4f,
    bones: d.vec4u,
    around: d.vec4u,
    /** Metres to the nearest opening, how firmly the point is held, and 1 under another layer. */
    edge: d.vec3f,
  })
  .$name('Rest');
const Thread = d.struct({ a: d.u32, b: d.u32, length: d.f32, kind: d.u32 }).$name('Thread');
const Near = d.struct({ at: d.vec3f, id: d.u32 }).$name('Near');
const Taken = d.struct({ rank: d.atomic(d.u32), reach: d.f32, middle: d.vec3f }).$name('Taken');

const cloth = tgpu.bindGroupLayout({
  points: { storage: d.arrayOf(d.vec4f), access: 'mutable' },
  rest: { storage: d.arrayOf(Rest), access: 'readonly' },
  orders: { uniform: Orders },
  fabric: { uniform: Fabric },
});
const motion = tgpu.bindGroupLayout({
  before: { storage: d.arrayOf(d.vec4f), access: 'mutable' },
  speeds: { storage: d.arrayOf(d.vec4f), access: 'mutable' },
  normals: { storage: d.arrayOf(d.vec4f), access: 'mutable' },
});
const weave = tgpu.bindGroupLayout({
  threads: { storage: d.arrayOf(Thread), access: 'readonly' },
  batch: { uniform: d.vec2u },
});
const taking = tgpu.bindGroupLayout({
  taken: { storage: Taken, access: 'mutable' },
  /** Where each point of the handful was from its middle, and how firmly it is in hand. */
  grips: { storage: d.arrayOf(d.vec4f), access: 'mutable' },
});

const byPoint = tgpu.computeFn({
  workgroupSize: [WORKGROUP],
  in: { gid: d.builtin.globalInvocationId },
});

/** Creates the kernels every garment is stepped with, `step` seconds at a time. */
export function createLoom(root: TgpuRoot, limbs: Limbs, step: number) {
  const { drift } = limbs;

  const falling = root.createComputePipeline({
    compute: byPoint(({ gid }) => {
      'use gpu';
      const i = gid.x;
      if (i >= std.arrayLength(cloth.$.points)) return;
      const orders = cloth.$.orders;
      const fabric = cloth.$.fabric;
      const rest = Rest(cloth.$.rest[i]);
      const at = d.vec3f(cloth.$.points[i].xyz);
      motion.$.before[i] = d.vec4f(at, 0);

      let speed = motion.$.speeds[i].xyz * std.exp(-fabric.damping * step);
      speed.y -= GRAVITY * step;
      // Air presses on the cloth's face and slides along it
      const normal = motion.$.normals[i].xyz;
      const against = std.dot(orders.wind - speed, normal);
      speed += normal * (against * (1 - std.exp(-fabric.air * step)));
      speed *= std.min(1, FASTEST / std.max(std.length(speed), 0.001));
      let next = at + speed * step;

      const follow = std.max(orders.follow, orders.hold * rest.edge.y);
      if (follow > 0) {
        const fitted = limbs.worn(rest.worn.xyz, rest.bones, rest.weights) + orders.offset;
        const away = fitted - next;
        // A held point may stray a little, more in a size too large
        const slack = std.select((orders.size.x - 0.9) * 0.12, d.f32(0), orders.follow > 0);
        const gap = std.length(away);
        next += away * ((follow * std.max(gap - std.max(slack, 0), 0)) / std.max(gap, 0.0001));
      }
      const grip = taking.$.grips[i];
      if (grip.w > 0 && orders.grip > 0) {
        const reach = std.select(taking.$.taken.reach, orders.reach, orders.reach > 0);
        const hand = std.mix(orders.eye + orders.along * reach, orders.home, orders.tug);
        const pull = (hand + grip.xyz - next) * (grip.w * orders.grip);
        next += pull * std.min(1, (step * 4) / std.max(std.length(pull), 0.0001));
      }
      cloth.$.points[i] = d.vec4f(next, 1);
    }),
  });

  const solving = root.createComputePipeline({
    compute: byPoint(({ gid }) => {
      'use gpu';
      if (gid.x >= weave.$.batch.y) return;
      const thread = Thread(weave.$.threads[weave.$.batch.x + gid.x]);
      const fabric = cloth.$.fabric;
      const size = cloth.$.orders.size;
      const a = cloth.$.points[thread.a].xyz;
      const b = cloth.$.points[thread.b].xyz;
      const between = b - a;
      const now = std.length(between);
      const kind = thread.kind;
      let scale = (size.x + size.y) * 0.5;
      if (kind === THREAD.weft) scale = size.x;
      if (kind === THREAD.warp) scale = size.y;
      const off = now - thread.length * scale;
      let give = fabric.stretch;
      if (kind === THREAD.shear) give = fabric.shear;
      if (kind === THREAD.fold) give = fabric.fold;
      // A long thread only stops the cloth stretching
      if (now < 1e-6 || (kind === THREAD.long && off < 0)) return;
      const move = between * (off / (now * (2 + give / (step * step))));
      cloth.$.points[thread.a] = d.vec4f(a + move, 1);
      cloth.$.points[thread.b] = d.vec4f(b - move, 1);
    }),
  });

  const resting = root.createComputePipeline({
    compute: byPoint(({ gid }) => {
      'use gpu';
      const i = gid.x;
      if (i >= std.arrayLength(cloth.$.points)) return;
      const orders = cloth.$.orders;
      const friction = cloth.$.fabric.friction;
      const lift = cloth.$.rest[i].worn.w;
      const before = motion.$.before[i].xyz;
      let at = d.vec3f(cloth.$.points[i].xyz);

      if (orders.filled > 0.01) {
        const body = drift(at, orders.filled);
        const deep = lift * orders.filled - body.near;
        if (deep > 0) {
          at += body.out * std.min(deep, 0.02);
          const slide = at - before - body.moved;
          const skid = slide - body.out * std.dot(slide, body.out);
          at -= skid * std.min(1, (friction * deep) / std.max(std.length(skid), 1e-6));
        }
      }
      if (at.y < lift) {
        const deep = lift - at.y;
        at.y = lift;
        const skid = d.vec3f(at.x - before.x, 0, at.z - before.z);
        at -= skid * std.min(1, (friction * 1.6 * deep) / std.max(std.length(skid), 1e-6));
      }
      cloth.$.points[i] = d.vec4f(at, 1);
      motion.$.speeds[i] = d.vec4f((at - before) / step, 0);
    }),
  });

  const facing = root.createComputePipeline({
    compute: byPoint(({ gid }) => {
      'use gpu';
      const i = gid.x;
      if (i >= std.arrayLength(cloth.$.points)) return;
      const around = d.vec4u(cloth.$.rest[i].around);
      const across = cloth.$.points[around.y].xyz - cloth.$.points[around.x].xyz;
      const down = cloth.$.points[around.w].xyz - cloth.$.points[around.z].xyz;
      const normal = std.cross(across, down);
      const length = std.length(normal);
      if (length > 1e-9) motion.$.normals[i] = d.vec4f(normal / length, 0);
    }),
  });

  const fitting = root.createComputePipeline({
    compute: byPoint(({ gid }) => {
      'use gpu';
      const i = gid.x;
      if (i >= std.arrayLength(cloth.$.points)) return;
      const rest = Rest(cloth.$.rest[i]);
      const at = limbs.worn(rest.worn.xyz, rest.bones, rest.weights) + cloth.$.orders.offset;
      cloth.$.points[i] = d.vec4f(at, 1);
      motion.$.before[i] = d.vec4f(at, 0);
      motion.$.speeds[i] = d.vec4f();
      motion.$.normals[i] = d.vec4f(0, 0, 1, 0);
      taking.$.grips[i] = d.vec4f();
    }),
  });

  // The point nearest the pointer's ray, of those about as near the one closest to the eye
  const ranking = root.createComputePipeline({
    compute: byPoint(({ gid }) => {
      'use gpu';
      const i = gid.x;
      if (i >= std.arrayLength(cloth.$.points)) return;
      const orders = cloth.$.orders;
      const from = cloth.$.points[i].xyz - orders.eye;
      const reach = std.dot(from, orders.along);
      const off = std.length(from - orders.along * reach);
      const rank = std.max(0, off - 0.012) + reach * 0.02;
      const packed = d.u32(std.min(rank * 0.5, 0.99) * 131072) << POINT_BITS;
      std.atomicMin(taking.$.taken.rank, packed | i);
    }),
  });
  const choosing = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      const i = std.atomicExchange(taking.$.taken.rank, 0xffffffff) & POINT_MASK;
      const middle = d.vec3f(cloth.$.points[i].xyz);
      taking.$.taken.middle = d.vec3f(middle);
      taking.$.taken.reach = std.dot(middle - cloth.$.orders.eye, cloth.$.orders.along);
    }),
  });
  const gripping = root.createComputePipeline({
    compute: byPoint(({ gid }) => {
      'use gpu';
      const i = gid.x;
      if (i >= std.arrayLength(cloth.$.points)) return;
      const from = cloth.$.points[i].xyz - taking.$.taken.middle;
      const near = 1 - std.smoothstep(HANDFUL * 0.35, HANDFUL, std.length(from));
      taking.$.grips[i] = d.vec4f(from, near);
    }),
  });

  // Cloth against itself: pushes apart two points that were not neighbours on the cutting table.
  // The grid sorts whichever garment is bound, just before that garment's steps
  const cells = grid.create(
    root,
    {
      capacity: 2 ** POINT_BITS,
      alive: (i) => {
        'use gpu';
        return i < std.arrayLength(cloth.$.points);
      },
    },
    {
      low: d.vec3f(-1.3, -0.02, -1.2),
      size: d.vec3f(3.2, 2.2, 3.2),
      sight: 0.025,
      item: Near,
      position: (i) => {
        'use gpu';
        return d.vec3f(cloth.$.points[i].xyz);
      },
      itemOf: (i) => {
        'use gpu';
        return Near({ at: cloth.$.points[i].xyz, id: i });
      },
    },
  );
  const parting = root.createComputePipeline({
    compute: byPoint(({ gid }) => {
      'use gpu';
      const i = gid.x;
      if (i >= std.arrayLength(cloth.$.points)) return;
      const at = d.vec3f(cloth.$.points[i].xyz);
      const worn = cloth.$.rest[i].worn.xyz;
      const under = cloth.$.rest[i].edge.z;
      let push = d.vec3f();
      let pushed = d.f32(0);
      const near = d.ref(cells.around(at));
      while (cells.next(near)) {
        const other = cells.neighbour(near);
        const away = at - other.at;
        const gap = std.length(away);
        if (other.id === i || gap < 1e-6 || gap > LAYER * 1.8) continue;
        const beneath = cloth.$.rest[other.id].edge.z;
        if (beneath !== under) {
          // Two pieces worn together keep their order, whichever side they are found on
          const out = std.select(motion.$.normals[i].xyz, motion.$.normals[other.id].xyz, beneath > under);
          const over = std.dot(away, out) * (beneath - under);
          if (over >= LAYER) continue;
          push += out * ((LAYER - over) * (beneath - under));
          pushed += 1;
          continue;
        }
        if (gap >= LAYER) continue;
        if (std.distance(worn, cloth.$.rest[other.id].worn.xyz) < LAYER * 1.7) continue;
        push += away * ((LAYER - gap) / gap);
        pushed += 1;
      }
      if (pushed > 0) cloth.$.points[i] = d.vec4f(at + push * (0.5 / pushed), 1);
    }),
  });

  /** Sews `pattern` up as cloth on the GPU. */
  const sew = (pattern: Pattern) => {
    const { count } = pattern;
    const Points = d.arrayOf(d.vec4f, count);
    const make = () => root.createBuffer(Points).$usage('storage');
    const buffers = {
      points: make(),
      before: make(),
      speeds: make(),
      normals: make(),
      grips: make(),
    };
    const rest = root.createBuffer(d.arrayOf(Rest, count)).$usage('storage');
    const packed = new ArrayBuffer(d.sizeOf(rest.dataType));
    const floats = new Float32Array(packed);
    const ints = new Uint32Array(packed);
    const stride = d.sizeOf(Rest) / 4;
    for (let i = 0; i < count; i++) {
      const at = i * stride;
      const row = i * 4;
      floats.set(pattern.worn.subarray(row, row + 4), at);
      floats.set(pattern.weights.subarray(row, row + 4), at + 4);
      ints.set(pattern.bones.subarray(row, row + 4), at + 8);
      ints.set(pattern.around.subarray(row, row + 4), at + 12);
      floats.set(pattern.edge.subarray(i * 3, i * 3 + 3), at + 16);
    }
    rest.write(packed);
    const threads = root
      .createBuffer(d.arrayOf(Thread, pattern.threads.byteLength / 16))
      .$usage('storage');
    threads.write(pattern.threads);

    const orders = root.createUniform(Orders);
    const fabric = root.createUniform(Fabric);
    const taken = root.createBuffer(Taken).$usage('storage');
    taken.write({ rank: 0xffffffff, reach: 0, middle: d.vec3f() });
    const { points, before, speeds, normals, grips } = buffers;
    const group = root.createBindGroup(cloth, { points, rest, orders, fabric });
    const moving = root.createBindGroup(motion, { before, speeds, normals });
    const hands = root.createBindGroup(taking, { taken, grips });
    const batches = pattern.batches.map(({ first, count: size }) => ({
      workgroups: Math.ceil(size / WORKGROUP),
      group: root.createBindGroup(weave, {
        threads,
        batch: root.createUniform(d.vec2u, d.vec2u(first, size)),
      }),
    }));
    const all = Math.ceil(count / WORKGROUP);
    const run = (
      pass: TgpuComputePass,
      pipeline: Parameters<TgpuComputePass['setPipeline']>[0],
      workgroups = all,
    ) => {
      pass.setPipeline(pipeline);
      pass.dispatchWorkgroups(workgroups);
    };
    let fresh = true;
    let wanted = false;

    return {
      pattern,
      points: buffers.points,
      normals: buffers.normals,
      orders,
      fabric,
      rest,

      /** Lays the garment out on the body again at the next step. */
      fit() {
        fresh = true;
      },
      /** Takes hold, at the next step, of what the ray in its orders meets first. */
      grab() {
        wanted = true;
      },

      /**
       * Runs one tick of `limbs.substeps` steps; `tick` counts from 0 within the frame. Its layers
       * keep apart when `layered`.
       */
      step(pass: TgpuComputePass, tick: number, layered = true) {
        pass.setBindGroup(group);
        pass.setBindGroup(moving);
        pass.setBindGroup(hands);
        if (fresh) {
          limbs.at(pass, 0);
          run(pass, fitting);
          fresh = false;
        }
        if (wanted) {
          run(pass, ranking);
          run(pass, choosing, 1);
          run(pass, gripping);
          wanted = false;
        }
        if (layered) cells.sort(pass);
        for (let k = 0; k < limbs.substeps; k++) {
          limbs.at(pass, tick * limbs.substeps + k);
          run(pass, falling);
          for (const batch of batches) {
            pass.setBindGroup(batch.group);
            run(pass, solving, batch.workgroups);
          }
          if (layered && k % 2 === 0) run(pass, parting);
          run(pass, resting);
        }
      },

      /** Turns the cloth's normals to its new shape, after the frame's last step. */
      settle(pass: TgpuComputePass) {
        pass.setBindGroup(group);
        pass.setBindGroup(moving);
        run(pass, facing);
      },
    };
  };

  return { sew };
}
export type Cloth = ReturnType<ReturnType<typeof createLoom>['sew']>;
