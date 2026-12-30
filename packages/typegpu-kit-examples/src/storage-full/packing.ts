import { randf } from '@typegpu/noise';
import { readback, type Frame } from '@typegpu/kit';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import {
  GONE,
  HELD,
  Item,
  KINDS,
  LIKE,
  OTHER,
  PACKED,
  PHOTO,
  SCREENSHOT,
  sdCase,
  sdItem,
  THROWN,
} from './files.ts';
import { CAPACITY, createTiles, NONE, Step } from './tiles.ts';

/** Where Other lives, which never leaves for long. */
const FIRST = {
  position: d.vec2f(0.42, 0.06),
  size: 0.05,
  goal: 0.23,
  kind: OTHER,
  state: PACKED,
  seed: 0.3,
};
/** Cells of the occupancy field across the case and its bulge, and their side. */
const CELL = 0.0062;
/** Cells along a block, which offers its deepest gap as a place for the next file. */
const BLOCK = 24;
const MAX_BLOCKS = 1200;
/** Fixed-point steps of a unit push, as atomics add integers only. */
const PARTS = 256;
const DEPTH_PARTS = 16384;
/** Where the counts keep each number: cells, filled cells, each kind's cells, then files out of the pack. */
export const COUNT = {
  cells: 0,
  filled: 1,
  kinds: 2,
  thrown: 2 + KINDS.length,
  held: 3 + KINDS.length,
};
const COUNTED = 4 + KINDS.length;
/** Room around the case for its bulge. */
const MARGIN = 0.26;

const Sums = d.struct({
  x: d.atomic(d.i32),
  y: d.atomic(d.i32),
  torque: d.atomic(d.i32),
  overlap: d.atomic(d.i32),
});

/**
 * Packs files of any outline into the case without overlap. Tiles list the files nearest to them,
 * and of those the nearest outline owns a cell or pixel, which is why files never overlap. Each step sums the contacts of every file over the cells, then moves,
 * turns and grows it until it touches. The deepest gap of each block gets the next file.
 */
export function createPacking(root: TgpuRoot) {
  const step = root.createUniform(Step);
  const items = root.createBuffer(d.arrayOf(Item, CAPACITY)).$usage('storage');
  const tiles = createTiles(root, step, items);
  const hand = root.createBuffer(d.arrayOf(d.u32, 2), [NONE, 0]).$usage('storage');
  const sums = root.createMutable(d.arrayOf(Sums, CAPACITY));
  const gaps = root.createMutable(d.arrayOf(d.atomic(d.u32), MAX_BLOCKS));
  // Cells in the case, cells covered, then covered cells per kind
  const counts = root.createBuffer(d.arrayOf(d.atomic(d.u32), COUNTED)).$usage('storage');
  const counting = counts.as('mutable');
  const read = readback.create(root, counts, { as: Uint32Array, hz: 60 });
  const moving = items.as('mutable');
  const still = items.as('readonly');
  const holding = hand.as('mutable');

  /** Direction away from a file at a point. */
  const away = (index: number, point: d.v2f) => {
    'use gpu';
    const e = CELL * 0.5;
    const here = sdItem(still.$[index], point, step.$.time);
    const slope = d.vec2f(
      sdItem(still.$[index], point + d.vec2f(e, 0), step.$.time) - here,
      sdItem(still.$[index], point + d.vec2f(0, e), step.$.time) - here,
    );
    return slope / std.max(std.length(slope), 1e-6);
  };

  /** Adds a push at a point to a file's sums. */
  const push = (index: number, point: d.v2f, force: d.v2f) => {
    'use gpu';
    const arm = (point - still.$[index].position) / still.$[index].size;
    std.atomicAdd(sums.$[index].x, d.i32(force.x * PARTS));
    std.atomicAdd(sums.$[index].y, d.i32(force.y * PARTS));
    std.atomicAdd(sums.$[index].torque, d.i32((arm.x * force.y - arm.y * force.x) * PARTS));
  };

  const fieldKernel = tgpu.computeFn({
    workgroupSize: [8, 8],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= step.$.cellCount.x || gid.y >= step.$.cellCount.y) return;
    const point = step.$.cellOrigin + (d.vec2f(gid.xy) + 0.5) * CELL;
    const wall = sdCase(point, step.$.bag);
    const near = tiles.nearest(point);
    if (wall > 0) {
      if (near.da < 0) {
        const e = CELL;
        const slope = d.vec2f(
          sdCase(point + d.vec2f(e, 0), step.$.bag) - wall,
          sdCase(point + d.vec2f(0, e), step.$.bag) - wall,
        );
        push(near.a, point, slope / -std.max(std.length(slope), 1e-6));
        std.atomicAdd(sums.$[near.a].overlap, 1);
      }
      return;
    }
    std.atomicAdd(counting.$[COUNT.cells], 1);
    const fromLast = point - step.$.last.xy;
    const kept = std.length(fromLast) < step.$.last.z;
    if (kept && near.da < 0) {
      push(near.a, point, fromLast / std.max(std.length(fromLast), 1e-4));
      std.atomicAdd(sums.$[near.a].overlap, 1);
    }
    if (near.da < step.$.swell) {
      std.atomicAdd(counting.$[COUNT.filled], 1);
      std.atomicAdd(counting.$[COUNT.kinds + still.$[near.a].kind], 1);
    }
    if (near.db < 0) {
      push(near.a, point, away(near.b, point));
      push(near.b, point, away(near.a, point));
      std.atomicAdd(sums.$[near.a].overlap, 1);
      std.atomicAdd(sums.$[near.b].overlap, 1);
    } else if (near.da > 0 && !kept) {
      // An empty cell leans the nearest file into the gap
      if (near.da < 0.05) push(near.a, point, away(near.a, point) * 0.12);
      const depth = std.min(near.da, -wall);
      const inBlock = (gid.y % BLOCK) * BLOCK + (gid.x % BLOCK);
      const block =
        std.intdiv(gid.y, BLOCK) * std.intdiv(step.$.cellCount.x + BLOCK - 1, BLOCK) +
        std.intdiv(gid.x, BLOCK);
      const packed = (d.u32(std.min(depth, 1) * DEPTH_PARTS) << 10) | inBlock;
      std.atomicMax(gaps.$[block], packed);
    }
  });

  const moveKernel = tgpu.computeFn({
    workgroupSize: [64],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= CAPACITY) return;
    const i = gid.x;
    const force =
      d.vec2f(
        d.f32(std.atomicExchange(sums.$[i].x, 0)),
        d.f32(std.atomicExchange(sums.$[i].y, 0)),
      ) / PARTS;
    const torque = d.f32(std.atomicExchange(sums.$[i].torque, 0)) / PARTS;
    const overlap = d.f32(std.atomicExchange(sums.$[i].overlap, 0));
    const item = Item(moving.$[i]);
    if (item.state === GONE) return;
    const dt = step.$.dt;
    item.age += dt;
    if (item.state === HELD) {
      item.velocity = std.mix(item.velocity, (step.$.hand - item.position) / dt, 0.25);
      item.position = std.mix(item.position, step.$.hand, 0.4);
      item.angle += std.clamp(item.velocity.x * 0.02, -0.03, 0.03) - item.angle * 0.02;
    } else if (item.state === THROWN) {
      item.velocity *= 1 - dt * 0.5;
      item.velocity.y += dt * 2.2;
      item.position += item.velocity * dt;
      item.angle += item.spin * dt;
      item.size *= 1 + dt * 0.55;
      if (item.age > 2.2) item.state = GONE;
      if (item.age > 1.1 && i === 0) {
        // Nobody gets rid of Other
        item.position = d.vec2f(FIRST.position);
        item.velocity = d.vec2f();
        item.spin = 0;
        item.angle = 0;
        item.size = FIRST.size;
        item.goal = FIRST.goal;
        item.state = PACKED;
        item.age = 0;
      }
    } else {
      // Contacts spread along the outline, whose length in cells is about 7 sizes
      const outline = std.max((item.size * 7) / CELL, 6);
      const pressure = overlap / outline;
      const shift = std.clamp((force / outline) * CELL * 1.6, d.vec2f(-0.02), d.vec2f(0.02));
      item.velocity = std.mix(item.velocity, shift, 0.5);
      item.position += item.velocity;
      const twist = ((torque / outline) * CELL * 1.6) / item.size;
      item.spin = std.mix(item.spin, std.clamp(twist, -0.05, 0.05), 0.5);
      item.angle += item.spin;
      // Other bears more pressure than the rest, so it always finds room
      const bears = std.select(d.f32(0.5), d.f32(0.75), item.kind === OTHER);
      const rate = std.clamp(1 - pressure / bears, -1, 1) * step.$.growth;
      item.size += (item.size * 1.5 + 0.02) * rate * dt;
      if (pressure < 0.2)
        item.goal = std.min(item.goal * (1 + dt * 0.12), std.max(item.goal, 0.34));
      item.size = std.clamp(item.size, 0.006, item.goal);
      item.pressure = std.mix(item.pressure, pressure, 0.2);
      if (sdCase(item.position, step.$.bag) > 0.12) {
        // Squeezed out over the wall. Packed velocities are per step, thrown ones per second
        item.state = THROWN;
        item.age = 0;
        item.velocity /= dt;
      }
    }
    if (item.state === THROWN) std.atomicAdd(counting.$[COUNT.thrown], 1);
    if (item.state === HELD) std.atomicAdd(counting.$[COUNT.held], 1);
    moving.$[i] = Item(item);
  });

  /** A gap's depth in a block, or 0 past the edge. */
  const depthAt = (x: number, y: number, columns: number, rows: number) => {
    'use gpu';
    if (x < 0 || y < 0 || x >= columns || y >= rows) return d.u32(0);
    return std.atomicLoad(gaps.$[y * columns + x]) >>> 10;
  };

  // One thread hands out slots, so no two gaps take the same one
  const birthKernel = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    holding.$[1] += 1;
    const turnOf = d.f32(holding.$[1] % 65536);
    randf.seed2(d.vec2f(turnOf * 0.0137, 0.37));
    const point = d.vec2f(step.$.hand);
    const order = step.$.order;

    // A new grip lets go of whatever the hand held
    if ((order === 1 || order === 2 || order === 5) && holding.$[0] !== NONE) {
      moving.$[holding.$[0]].state = PACKED;
      holding.$[0] = NONE;
    }
    if (order === 1) {
      let best = d.u32(NONE);
      let least = d.f32(0.03);
      for (let i = d.u32(0); i < CAPACITY; i++) {
        if (moving.$[i].state === PACKED) {
          const distance = sdItem(moving.$[i], point, step.$.time);
          if (distance < least) {
            least = distance;
            best = i;
          }
        }
      }
      holding.$[0] = best;
      if (best !== NONE) moving.$[best].state = HELD;
    }
    if (order === 3 && holding.$[0] !== NONE) {
      const held = holding.$[0];
      const inside = sdCase(moving.$[held].position, step.$.bag) < 0.02;
      moving.$[held].state = std.select(d.u32(THROWN), d.u32(PACKED), inside);
      moving.$[held].velocity = std.select(moving.$[held].velocity, d.vec2f(), inside);
      moving.$[held].age = 0;
      holding.$[0] = NONE;
    }

    if (step.$.sweep !== 0) {
      let cleared = d.u32(0);
      for (let i = d.u32(0); i < CAPACITY; i++) {
        // A burst takes what the hand holds too
        const grabbed = moving.$[i].state === HELD && step.$.sweep === 1 && i !== 0;
        if (moving.$[i].state !== PACKED && !grabbed) continue;
        if (grabbed) holding.$[0] = NONE;
        if (moving.$[i].kind === OTHER && step.$.sweep === 2) {
          moving.$[i].goal = std.min(moving.$[i].goal * 1.12, 0.34);
          continue;
        }
        if (i === 0) continue;
        if (
          step.$.sweep === 2 &&
          (moving.$[i].size > 0.05 || moving.$[i].size < 0.026 || cleared >= 6)
        )
          continue;
        cleared += 1;
        const from = moving.$[i].position / step.$.bag.half;
        const kick = d.vec2f(randf.sample() - 0.5, randf.sample() - 0.5);
        moving.$[i].state = THROWN;
        moving.$[i].age = 0;
        moving.$[i].spin = (randf.sample() - 0.5) * 14;
        moving.$[i].velocity =
          from * d.vec2f(3.4, 2.6) * (0.7 + randf.sample()) + kick * 1.6 + d.vec2f(0, -1.1);
        if (moving.$[i].kind === OTHER) {
          // The other Others leave the stage first, wherever they stood
          const out = from / std.max(std.length(from), 0.05);
          moving.$[i].velocity = out * d.vec2f(5, 4.2) * (0.9 + randf.sample() * 0.4);
        }
      }
      return;
    }

    let slot = d.u32(1);
    if (order === 2 || order === 4 || order === 5) {
      while (slot < CAPACITY && moving.$[slot].state !== GONE) slot += 1;
      if (slot < CAPACITY) {
        const born = Item();
        born.position = d.vec2f(point);
        born.seed = randf.sample();
        born.angle = (randf.sample() - 0.5) * 0.5;
        born.kind = PHOTO;
        born.size = 0.42;
        born.goal = 0.42;
        born.state = HELD;
        if (order === 4) {
          born.kind = d.u32(randf.sample() * 8) % 8;
          born.size = 0.05;
          born.goal = 0.12;
          born.state = PACKED;
        } else if (order === 5) {
          born.kind = LIKE;
          born.size = 0.17;
          born.goal = 0.2;
        }
        if (order !== 4) holding.$[0] = slot;
        moving.$[slot] = Item(born);
        slot += 1;
      }
    }

    const columns = d.i32(std.intdiv(step.$.cellCount.x + BLOCK - 1, BLOCK));
    const rows = d.i32(std.intdiv(step.$.cellCount.y + BLOCK - 1, BLOCK));
    const total = columns * rows;
    let births = d.u32(0);
    // Start somewhere else each time so no corner fills first
    const start = d.i32(randf.sample() * d.f32(total));
    for (let n = d.i32(0); n < total; n++) {
      if (births >= step.$.births) break;
      const at = (n + start) % total;
      const x = at % columns;
      const y = std.intdiv(at, columns);
      const packed = std.atomicLoad(gaps.$[at]);
      const depth = packed >>> 10;
      const radius = d.f32(depth) / DEPTH_PARTS;
      if (radius < step.$.gap) continue;
      // Only the deepest gap among its neighbours, so two files never start in one
      let deepest = true;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const other = depthAt(x + dx, y + dy, columns, rows);
          if (other > depth || (other === depth && (dy < 0 || (dy === 0 && dx < 0)))) {
            deepest = false;
          }
        }
      }
      if (!deepest) continue;
      while (slot < CAPACITY && moving.$[slot].state !== GONE) slot += 1;
      if (slot >= CAPACITY) break;
      const inBlock = packed & 1023;
      const cell = d.vec2f(
        d.f32(x * BLOCK + d.i32(inBlock % BLOCK)),
        d.f32(y * BLOCK + d.i32(std.intdiv(inBlock, BLOCK))),
      );
      // Seeds of its own, as consecutive draws of one stream pair kinds with angles
      randf.seed2(d.vec2f(d.f32(slot) * 0.731, turnOf * 0.0193));
      randf.sample();
      const born = Item();
      born.position = step.$.cellOrigin + (cell + 0.5) * CELL;
      born.seed = randf.sample();
      born.angle = (randf.sample() - 0.5) * 2.4;
      // Screenshots are everywhere, and Other always finds room
      let kind = d.u32(randf.sample() * 9);
      if (kind > OTHER) kind = SCREENSHOT;
      if (kind === OTHER && randf.sample() < 0.4) kind = PHOTO;
      born.kind = kind;
      born.size = std.min(radius * 0.35, 0.05);
      born.goal = std.clamp(radius * 1.15, 0.02, 0.24) * (0.75 + randf.sample() * 0.45);
      born.state = PACKED;
      moving.$[slot] = Item(born);
      births += 1;
    }
  });

  const wipeKernel = tgpu.computeFn({
    workgroupSize: [64],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x < MAX_BLOCKS) std.atomicStore(gaps.$[gid.x], 0);
    if (gid.x < COUNTED) std.atomicStore(counting.$[gid.x], 0);
  });

  const field = root.createComputePipeline({ compute: fieldKernel });
  const move = root.createComputePipeline({ compute: moveKernel });
  const birth = root.createComputePipeline({ compute: birthKernel });
  const wipe = root.createComputePipeline({ compute: wipeKernel });

  // The first file is Other, which never leaves
  items.patch({ 0: { ...FIRST, size: 0.16 } });

  let cells = d.vec2u(1, 1);

  return {
    step,
    items: still,
    hand: hand.as('readonly'),
    tiles,
    counts: read,
    /** The counts themselves, to wait for before the first frame. */
    tally: counts,

    /** Lays the grids over a case of `half` size and a screen from `from` to `to`, in world units. */
    fit(half: d.v2f, from: d.v2f, to: d.v2f) {
      tiles.fit(from, to);
      const reach = d.vec2f(half.x + MARGIN, half.y + MARGIN);
      cells = d.vec2u(Math.ceil((reach.x * 2) / CELL), Math.ceil((reach.y * 2) / CELL));
      step.patch({
        cellOrigin: d.vec2f(-reach.x, -reach.y),
        cellCount: cells,
      });
    },

    /** Lists, measures, moves and adds files, in a compute pass the caller opened. */
    advance(pass: TgpuComputePass) {
      pass.setPipeline(wipe);
      pass.dispatchWorkgroups(Math.ceil(MAX_BLOCKS / 64));
      tiles.list(pass);
      pass.setPipeline(field);
      pass.dispatchWorkgroups(Math.ceil(cells.x / 8), Math.ceil(cells.y / 8));
      pass.setPipeline(move);
      pass.dispatchWorkgroups(Math.ceil(CAPACITY / 64));
      pass.setPipeline(birth);
      pass.dispatchWorkgroups(1);
    },

    capture(frame: Frame) {
      read.capture(frame);
    },
  };
}

export type Packing = ReturnType<typeof createPacking>;
