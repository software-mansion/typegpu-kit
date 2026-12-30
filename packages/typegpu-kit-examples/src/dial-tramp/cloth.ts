// The keys' fabrics: extended position-based dynamics on a grid of nodes per key, one kernel a step

import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { HEIGHT, KEYS, RING, type Layout } from './layout.ts';
import { NODES, RATE, REACH, SIDE, STEP, swap, THREADS, type State } from './state.ts';

const GROUP = 64;
/** Fixed-point units of a ball's speed in `pushes`. */
export const PARTS = 2 ** 22;
/** A ball's mass, in fabrics of a digit's key. */
const BALL_MASS = 0.55;
/** Friction between ball and fabric. */
const GRIP = 0.5;
/** How much stiffer the hem's webbing is than a thread. */
const WEBBING = 3;
/** Where a coil hooks onto the ring, in radii, and its length at rest as a share of the gap. */
const HOOK = RING.middle - 0.02;
const COIL_REST = 0.62;

const LINKS = THREADS.map((step, index) => ({ step, index }));
/** Where a node's bends lead, as steps along the grid. */
const BENDS = [
  [2, 0],
  [-2, 0],
  [0, 2],
  [0, -2],
].map(([x, y]) => d.vec2i(x!, y!));

/** What a node of the cloth looks like once the frame's steps are done. */
export const Skin = d.struct({
  position: d.vec3f,
  /** How far the threads here are stretched, as a share of their length. */
  stretch: d.f32,
  normal: d.vec3f,
});

/** The move that brings `offset` back to `rest`, for a link of stiffness `k` and end weights `w`. */
const pull = (offset: d.v3f, rest: number, k: number, w: number) => {
  'use gpu';
  const long = std.max(std.length(offset), 1e-6);
  const share = w / (2 * w + (RATE * RATE) / k);
  return offset * ((-(long - rest) * share) / long);
};

const inside = (cell: d.v2i) => {
  'use gpu';
  return cell.x >= 0 && cell.y >= 0 && cell.x < SIDE && cell.y < SIDE;
};

export function createCloth(root: TgpuRoot, state: State) {
  const { count, flat, world, places, nodes, balls, near, pushes } = state;
  const skin = root.createMutable(d.arrayOf(Skin, count));

  const step = tgpu.computeFn({
    workgroupSize: [GROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const index = gid.x;
    if (index >= count) return;
    const key = std.intdiv(index, NODES);
    const own = index % NODES;
    const first = d.i32(key * NODES);
    const cell = d.vec2i(d.i32(own % SIDE), d.i32(std.intdiv(own, SIDE)));
    const at = places.$[key].at;
    const pulse = places.$[key].pulse;
    const disc = flat.$[own].at;
    const here = swap.$.from[index].xyz;
    const before = nodes.$[index].xyz;
    // A node's mass is the fabric it stands for, so its weight falls with the key's area
    const w = 1 / (at.w * at.w);
    const taut = world.$.taut * at.w;

    let moved = d.vec3f();
    let stretch = d.f32(0);
    for (const thread of tgpu.unroll(LINKS)) {
      const next = cell + thread.step;
      if (inside(next)) {
        const other = next.y * SIDE + next.x;
        const there = flat.$[other].at;
        const rest = std.distance(disc.xy, there.xy) * taut;
        const offset = here - swap.$.from[first + other].xyz;
        const hem = disc.z * there.z;
        moved += pull(
          offset,
          rest,
          world.$.thread * flat.$[own].threads[thread.index]! * (1 + hem * (WEBBING - 1)),
          w,
        );
        stretch += std.max(std.length(offset) / rest - 1, 0) * 0.125;
      }
    }
    for (const link of tgpu.unroll(BENDS)) {
      const next = cell + link;
      if (inside(next)) {
        const other = next.y * SIDE + next.x;
        const rest = std.distance(disc.xy, flat.$[other].at.xy) * taut;
        moved += pull(here - swap.$.from[first + other].xyz, rest, world.$.bend, w);
      }
    }
    if (disc.w > 0) {
      const hook = at.xyz + d.vec3f(disc.x, 0, disc.y) * (HOOK * at.w);
      const rest = (HOOK - 1) * COIL_REST * at.w;
      const offset = here - hook;
      // Coils only pull
      if (std.length(offset) > rest) {
        moved += pull(offset, rest, world.$.coil, w);
      }
    }
    let now = here + moved;

    // Balls: the node leaves the sphere, drags along it, and hands the ball what it took
    let mask = near.$[key];
    for (let guard = 0; guard < 16; guard++) {
      if (mask === 0) break;
      const ball = std.firstTrailingBit(mask);
      mask = mask & (mask - 1);
      const sphere = balls.$[ball];
      const from = now - sphere.position;
      const deep = std.length(from) - sphere.radius * sphere.size;
      if (deep < 0) {
        const out = from / std.max(std.length(from), 1e-5);
        const slip = now - before - sphere.velocity * STEP;
        const along = slip - out * std.dot(slip, out);
        const hold = std.min(1, (GRIP * -deep) / std.max(std.length(along), 1e-7));
        const shift = out * -deep - along * hold;
        now += shift;
        const push = shift * (-(RATE * PARTS) / (w * NODES * BALL_MASS));
        std.atomicAdd(pushes.$[ball * 4], d.i32(push.x));
        std.atomicAdd(pushes.$[ball * 4 + 1], d.i32(push.y));
        std.atomicAdd(pushes.$[ball * 4 + 2], d.i32(push.z));
      }
    }
    now.y = std.max(now.y, HEIGHT.floor + 0.04);

    let velocity = (now - before) * RATE;
    velocity *= std.exp(-(world.$.drag + pulse.z) * STEP);
    velocity.y += (pulse.x - world.$.gravity) * STEP;
    // Nothing here moves faster than this unless the input is broken
    velocity *= std.min(1, 60 / std.max(std.length(velocity), 1e-3));
    nodes.$[index] = d.vec4f(now, stretch);
    swap.$.into[index] = d.vec4f(now + velocity * STEP, 0);
  });

  const dress = tgpu.computeFn({
    workgroupSize: [GROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const index = gid.x;
    if (index >= count) return;
    const own = index % NODES;
    const first = d.i32(index - own);
    const cell = d.vec2i(d.i32(own % SIDE), d.i32(std.intdiv(own, SIDE)));
    const node = nodes.$[index];
    let across = d.vec3f();
    let down = d.vec3f();
    let stretch = node.w / 9;
    for (const thread of tgpu.unroll(LINKS)) {
      const next = std.clamp(cell + thread.step * REACH, d.vec2i(0), d.vec2i(SIDE - 1));
      const other = nodes.$[first + next.y * SIDE + next.x];
      const way = other.xyz - node.xyz;
      stretch += other.w / 9;
      const slope = flat.$[own].slopes[thread.index]!;
      across += way * slope.x;
      down += way * slope.y;
    }
    const old = skin.$[index];
    skin.$[index] = Skin({
      position: node.xyz,
      stretch: std.mix(old.stretch, stretch, 0.5),
      normal: std.normalize(std.cross(down, across)),
    });
  });

  const groups = [0, 1].map((k) =>
    root.createBindGroup(swap, { from: state.predicted[k]!, into: state.predicted[1 - k]! }),
  );
  const stepping = root.createComputePipeline({ compute: step });
  const dressing = root.createComputePipeline({ compute: dress });
  const sweep = Math.ceil(count / GROUP);
  let turn = 0;

  return {
    skin,

    /** Lays every fabric flat in its ring. */
    lay({ keys }: Layout) {
      const lie = new Float32Array(count * 4);
      const disc = state.disc;
      for (let key = 0; key < KEYS; key++) {
        const { x, z, radius } = keys[key]!;
        for (let i = 0; i < NODES; i++) {
          lie[(key * NODES + i) * 4] = x + disc[i]!.at.x * radius;
          lie[(key * NODES + i) * 4 + 2] = z + disc[i]!.at.y * radius;
        }
      }
      state.nodes.write(lie);
      for (const buffer of state.predicted) buffer.write(lie);
    },

    step(pass: TgpuComputePass) {
      pass.setPipeline(stepping);
      pass.setBindGroup(swap, groups[turn]!);
      pass.dispatchWorkgroups(sweep);
      turn = 1 - turn;
    },

    /** Turns the nodes into what the drawings read. */
    dress(pass: TgpuComputePass) {
      pass.setPipeline(dressing);
      pass.dispatchWorkgroups(sweep);
    },
  };
}

export type Cloth = ReturnType<typeof createCloth>;
