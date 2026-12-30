// The cloth: extended position-based dynamics over a sewn garment, with friction on the body and
// the floor, against itself, and held by the pointer or by nobody's hand

import { grid } from '@typegpu/kit';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { drift, worn, type Limbs } from './limbs.ts';
import { THREAD, type Pattern } from './pattern.ts';
import { cloth, Fabric, motion, Orders, Rest, Taken, taking, Thread, weave } from './weave.ts';

const WORKGROUP = 64;
/** Metres kept between two layers of cloth, and the radius of the patch a point stands for. */
const LAYER = 0.009;
const PATCH = 0.014;
const GRAVITY = 9.81;
/** No point moves faster, in metres a second, however wild the drag. */
const FASTEST = 9;
/** Metres a second a point catches up with the fitting pose at most. */
const CATCHING = 6;
/** How firmly a smoothing hand brings cloth back to its cut. */
const SMOOTHING = 0.012;
/** Metres round the point grabbed that come along. */
const HANDFUL = 0.075;
/** Bits of a candidate's rank that name its point. */
const POINT_BITS = 15;
const POINT_MASK = 0x7fff;

const byPoint = tgpu.computeFn({
  workgroupSize: [WORKGROUP],
  in: { gid: d.builtin.globalInvocationId },
});

/** Creates the kernels every garment is stepped with, `step` seconds at a time. */
export function createLoom(root: TgpuRoot, limbs: Limbs, step: number) {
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

      const held = rest.edge.y;
      const holding = orders.hold * (0.4 + held * 0.6) * std.sign(held);
      // Hands that smooth a skirt bring it back to how it was cut
      const smoothed = orders.hands * std.saturate(rest.clear) * SMOOTHING;
      const follow = std.max(std.max(orders.follow, holding), smoothed);
      if (follow > 0) {
        const fitted = worn(rest.worn.xyz, rest.bones, rest.weights) + orders.offset;
        const away = fitted - next;
        // The less firmly it is held the further it may stray, and in a size too large more so
        const stray = std.max((orders.size.x - 0.9) * 0.12, 0.002) / std.max(held, 0.01);
        const slack = std.select(stray, d.f32(0), std.max(orders.follow, smoothed) > 0);
        const gap = std.length(away);
        const by = std.min(follow * std.max(gap - slack, 0), CATCHING * step);
        next += away * (by / std.max(gap, 0.0001));
      }
      const grip = taking.$.grips[i];
      if (grip.w > 0 && orders.grip > 0) {
        const reach = std.select(taking.$.taken.reach, orders.reach, orders.reach > 0);
        const hand = std.mix(orders.eye + orders.along * reach, orders.home, orders.tug);
        const pull = (hand + grip.xyz - next) * (grip.w * orders.grip);
        next += pull * std.min(1, (step * 4) / std.max(std.length(pull), 0.0001));
      }
      cloth.$.points[i] = d.vec4f(next, 1);
      motion.$.speeds[i] = d.vec4f();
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
      const kind = thread.kind & 255;
      const weft = d.f32(thread.kind >>> 8) / 255;
      const scale = std.sqrt(std.mix(size.y * size.y, size.x * size.x, weft));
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
      let at = cloth.$.points[i].xyz + motion.$.speeds[i].xyz;

      if (orders.filled > 0.01) {
        const body = drift(
          at,
          orders.filled,
          std.sign(cloth.$.rest[i].clear) * (1 - orders.hands),
          cloth.$.rest[i].clear - 1,
        );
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

  // Which way the cloth faces between each point's neighbours, or `smooth`, over two threads each
  // way: gathers crumple from one thread to the next, which layers must feel and the eye must not
  const facing = (smooth: boolean) =>
    root.createComputePipeline({
      compute: byPoint(({ gid }) => {
        'use gpu';
        const i = gid.x;
        if (i >= std.arrayLength(cloth.$.points)) return;
        const around = d.vec4u(cloth.$.rest[i].around);
        let across = cloth.$.points[around.y].xyz - cloth.$.points[around.x].xyz;
        let down = cloth.$.points[around.w].xyz - cloth.$.points[around.z].xyz;
        if (smooth) {
          const left = cloth.$.rest[around.x].around.x;
          const right = cloth.$.rest[around.y].around.y;
          const above = cloth.$.rest[around.z].around.z;
          const below = cloth.$.rest[around.w].around.w;
          across += (cloth.$.points[right].xyz - cloth.$.points[left].xyz) * 0.5;
          down += (cloth.$.points[below].xyz - cloth.$.points[above].xyz) * 0.5;
        }
        const normal = std.cross(across, down);
        const length = std.length(normal);
        if (length > 1e-9) motion.$.normals[i] = d.vec4f(normal / length, 0);
      }),
    });
  const feeling = facing(false);
  const showing = facing(true);

  const fitting = root.createComputePipeline({
    compute: byPoint(({ gid }) => {
      'use gpu';
      const i = gid.x;
      if (i >= std.arrayLength(cloth.$.points)) return;
      const rest = Rest(cloth.$.rest[i]);
      const at = worn(rest.worn.xyz, rest.bones, rest.weights) + cloth.$.orders.offset;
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

  // Cloth against itself: each point keeps to its side of the patch of cloth round any other near it.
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
      item: d.u32,
      position: (i) => {
        'use gpu';
        return d.vec3f(cloth.$.points[i].xyz);
      },
      itemOf: (i) => {
        'use gpu';
        return i;
      },
    },
  );
  const parting = root.createComputePipeline({
    compute: byPoint(({ gid }) => {
      'use gpu';
      const i = gid.x;
      if (i >= std.arrayLength(cloth.$.points)) return;
      const at = d.vec3f(cloth.$.points[i].xyz);
      const rest = Rest(cloth.$.rest[i]);
      const normal = d.vec3f(motion.$.normals[i].xyz);
      // Gathers lie closer together than plain cloth does
      const left = cloth.$.rest[rest.around.x].worn.xyz;
      const right = cloth.$.rest[rest.around.y].worn.xyz;
      const layer = std.min(LAYER, std.distance(left, right) * 0.45);
      let push = d.vec3f();
      let pushed = d.f32(0);
      const near = d.ref(cells.around(at));
      while (cells.next(near)) {
        const other = cells.neighbour(near);
        const beside = d.vec3f(cloth.$.points[other].xyz);
        const away = at - beside;
        if (other === i || std.dot(away, away) > PATCH * PATCH + LAYER * LAYER) continue;
        const out = motion.$.normals[other].xyz;
        const over = std.dot(away, out);
        if (std.abs(over) >= layer || std.length(away - out * over) > PATCH) continue;
        const beneath = cloth.$.rest[other].under;
        let side = std.sign(over);
        if (beneath !== rest.under) {
          // Two pieces worn together keep their order, whichever side they are found on
          side = beneath - rest.under;
        } else {
          // Its own neighbours on the cutting table are no other layer, unless folded on to it
          const sewn = std.distance(rest.worn.xyz, cloth.$.rest[other].worn.xyz) < 0.02;
          if (sewn && std.dot(out, normal) > 0) continue;
          if (std.any(std.eq(rest.around, d.vec4u(other)))) continue;
          // Lying in one plane and facing one way, it is the same sheet drawn together
          if (std.dot(out, normal) > 0.4 && std.abs(over) < layer * 0.4) continue;
        }
        push += out * (side * layer - over);
        pushed += 1;
      }
      // Moved by the next pass, as its neighbours read where it is now
      if (pushed > 0) motion.$.speeds[i] = d.vec4f(push * (0.5 / pushed), 0);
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
      floats.set(pattern.edge.subarray(i * 4, i * 4 + 4), at + 16);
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
    // Made now, not as the garment is first put on
    for (const each of [group, moving, hands, ...batches.map((batch) => batch.group)]) {
      root.unwrap(each);
    }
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
        if (layered) {
          run(pass, feeling);
          cells.sort(pass);
        }
        for (let k = 0; k < limbs.substeps; k++) {
          limbs.at(pass, tick * limbs.substeps + k);
          run(pass, falling);
          for (const batch of batches) {
            pass.setBindGroup(batch.group);
            run(pass, solving, batch.workgroups);
          }
          if (layered) run(pass, parting);
          run(pass, resting);
        }
      },

      /** Turns the cloth's normals to its new shape, after the frame's last step. */
      settle(pass: TgpuComputePass) {
        pass.setBindGroup(group);
        pass.setBindGroup(moving);
        run(pass, showing);
      },
    };
  };

  return { sew };
}
export type Cloth = ReturnType<ReturnType<typeof createLoom>['sew']>;
