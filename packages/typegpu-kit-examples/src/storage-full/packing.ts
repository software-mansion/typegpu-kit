import { randf } from '@typegpu/noise';
import { readback, type Frame } from '@typegpu/kit';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import {
  Case,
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

export const CAPACITY = 768;
const NONE = 0xffffffff;
/** Files each tile lists, nearest first. */
const LISTED = 16;
const MAX_TILES = 7000;
const TILE = 0.05;
/** Cells of the occupancy field across the case and its bulge, and their side. */
const CELL = 0.0062;
/** Cells along a block, which offers its deepest gap as a place for the next file. */
const BLOCK = 24;
const MAX_BLOCKS = 1200;
/** Fixed-point steps of a unit push, as atomics add integers only. */
const PARTS = 256;
const DEPTH_PARTS = 16384;
/** Room around the case for its bulge. */
const MARGIN = 0.16;

const Sums = d.struct({
  x: d.atomic(d.i32),
  y: d.atomic(d.i32),
  torque: d.atomic(d.i32),
  overlap: d.atomic(d.i32),
});

/** What a step reads: the case, the grids over it and what the hand and the script ask for. */
export const Step = d.struct({
  bag: Case,
  /** World rectangle of the tiles, which cover the screen. */
  tileOrigin: d.vec2f,
  tileCount: d.vec2u,
  cellOrigin: d.vec2f,
  cellCount: d.vec2u,
  hand: d.vec2f,
  tile: d.f32,
  time: d.f32,
  dt: d.f32,
  /** The smallest gap worth a file, as the radius of the circle that fits. */
  gap: d.f32,
  /** How far every file swells over its outline to close what no file fits. */
  swell: d.f32,
  growth: d.f32,
  /** Centre and radius of the one gap kept open for the last file, or a radius of 0. */
  last: d.vec3f,
  /** 1 takes the file under the hand, 2 brings a new photo, 3 lets go, 4 adds a file there, 5 a heart. */
  order: d.u32,
  /** 1 throws every file but the first out of the case, 2 deletes a few of the smallest. */
  sweep: d.u32,
  /** The most files one step adds. */
  births: d.u32,
});

export const Nearest = d.struct({ a: d.u32, b: d.u32, da: d.f32, db: d.f32 });

/**
 * Packs files of any outline into the case without overlap. Tiles list the files nearest to them,
 * so a cell or pixel finds its two nearest outlines exactly. The nearer owns the point, which is
 * why files never overlap. Each step sums the contacts of every file over the cells, then moves,
 * turns and grows it until it touches. The deepest gap of each block gets the next file.
 */
export function createPacking(root: TgpuRoot) {
  const step = root.createUniform(Step);
  const items = root.createBuffer(d.arrayOf(Item, CAPACITY)).$usage('storage');
  const tiles = root.createBuffer(d.arrayOf(d.u32, MAX_TILES * LISTED)).$usage('storage');
  const hand = root.createBuffer(d.arrayOf(d.u32, 2), [NONE, 0]).$usage('storage');
  const sums = root.createMutable(d.arrayOf(Sums, CAPACITY));
  const gaps = root.createMutable(d.arrayOf(d.atomic(d.u32), MAX_BLOCKS));
  // Cells in the case, cells covered, then covered cells per kind
  const counts = root
    .createBuffer(d.arrayOf(d.atomic(d.u32), 2 + KINDS.length))
    .$usage('storage');
  const counting = counts.as('mutable');
  const read = readback.create(root, counts, { as: Uint32Array, hz: 60 });
  const moving = items.as('mutable');
  const still = items.as('readonly');
  const listing = tiles.as('mutable');
  const listed = tiles.as('readonly');
  const holding = hand.as('mutable');

  /** Where the list of the tile under a point starts. */
  const listAt = (point: d.v2f) => {
    'use gpu';
    const at = std.clamp(
      d.vec2i(std.floor((point - step.$.tileOrigin) / step.$.tile)),
      d.vec2i(0),
      d.vec2i(step.$.tileCount) - 1,
    );
    return (d.u32(at.y) * step.$.tileCount.x + d.u32(at.x)) * LISTED;
  };

  /** The two packed files whose outlines are nearest to a point. */
  const nearest = (point: d.v2f) => {
    'use gpu';
    const from = listAt(point);
    const found = Nearest({ a: NONE, b: NONE, da: 9, db: 9 });
    for (let k = d.u32(0); k < LISTED; k++) {
      const index = listed.$[from + k];
      if (index === NONE) break;
      if (still.$[index].state === PACKED) {
        const distance = sdItem(still.$[index], point, step.$.time);
        if (distance < found.da) {
          found.b = found.a;
          found.db = found.da;
          found.a = index;
          found.da = distance;
        } else if (distance < found.db) {
          found.b = index;
          found.db = distance;
        }
      }
    }
    return found;
  };

  /** The topmost thrown file over a point and the distance to it, larger ones being nearer the eye. */
  const topmost = (point: d.v2f, margin: number) => {
    'use gpu';
    const from = listAt(point);
    const found = Nearest({ a: NONE, b: NONE, da: 9, db: 9 });
    let largest = d.f32(0);
    for (let k = d.u32(0); k < LISTED; k++) {
      const index = listed.$[from + k];
      if (index === NONE) break;
      if (still.$[index].state !== THROWN || still.$[index].size <= largest) continue;
      const distance = sdItem(still.$[index], point, step.$.time);
      if (distance < margin) {
        found.a = index;
        found.da = distance;
        largest = still.$[index].size;
      }
    }
    return found;
  };

  /** Distance to the nearest thrown file, for its shadow. */
  const aloft = (point: d.v2f) => {
    'use gpu';
    const from = listAt(point);
    let least = d.f32(9);
    for (let k = d.u32(0); k < LISTED; k++) {
      const index = listed.$[from + k];
      if (index === NONE) break;
      if (still.$[index].state === THROWN) {
        least = std.min(least, sdItem(still.$[index], point, step.$.time));
      }
    }
    return least;
  };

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

  const listKernel = tgpu.computeFn({
    workgroupSize: [64],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const columns = step.$.tileCount.x;
    if (gid.x >= columns * step.$.tileCount.y) return;
    const tile = d.vec2f(d.f32(gid.x % columns), d.f32(std.intdiv(gid.x, columns)));
    const centre = step.$.tileOrigin + (tile + 0.5) * step.$.tile;
    const indices = d.arrayOf(d.u32, LISTED)();
    const distances = d.arrayOf(d.f32, LISTED)();
    let count = d.u32(0);
    for (let i = d.u32(0); i < CAPACITY; i++) {
      const state = still.$[i].state;
      if (state === GONE || state === HELD) continue;
      // Skip outlines that cannot be near before measuring them
      const loose = std.distance(still.$[i].position, centre) - still.$[i].size * 1.6;
      if (count === LISTED && loose > distances[LISTED - 1]) continue;
      if (loose > 0.5) continue;
      const distance = sdItem(still.$[i], centre, step.$.time);
      if (count === LISTED && distance >= distances[LISTED - 1]) continue;
      let k = std.min(count, d.u32(LISTED - 1));
      while (k > 0) {
        if (distances[k - 1] <= distance) break;
        distances[k] = distances[k - 1];
        indices[k] = indices[k - 1];
        k -= 1;
      }
      distances[k] = distance;
      indices[k] = i;
      count = std.min(count + 1, d.u32(LISTED));
    }
    // A file farther than the nearest by the tile's diagonal is nearest nowhere in it. A little more
    // keeps the seams the shading reads, and thrown ones overlap, so all over the tile stay
    const reach = std.max(distances[0] + step.$.tile * 1.5 + 0.12, step.$.tile);
    for (let k = d.u32(0); k < LISTED; k++) {
      const kept = k < count && distances[k] < reach;
      listing.$[gid.x * LISTED + k] = std.select(d.u32(NONE), indices[k], kept);
    }
  });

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
    const near = nearest(point);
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
    std.atomicAdd(counting.$[0], 1);
    const fromLast = point - step.$.last.xy;
    const kept = std.length(fromLast) < step.$.last.z;
    if (kept && near.da < 0) {
      push(near.a, point, fromLast / std.max(std.length(fromLast), 1e-4));
      std.atomicAdd(sums.$[near.a].overlap, 1);
    }
    if (near.da < step.$.swell) {
      std.atomicAdd(counting.$[1], 1);
      std.atomicAdd(counting.$[2 + still.$[near.a].kind], 1);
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
      if (pressure < 0.2) item.goal = std.min(item.goal * (1 + dt * 0.12), std.max(item.goal, 0.34));
      item.size = std.clamp(item.size, 0.006, item.goal);
      item.pressure = std.mix(item.pressure, pressure, 0.2);
      if (sdCase(item.position, step.$.bag) > 0.12) item.state = THROWN;
    }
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
        if (moving.$[i].state !== PACKED) continue;
        if (moving.$[i].kind === OTHER && step.$.sweep === 2) {
          moving.$[i].goal = std.min(moving.$[i].goal * 1.12, 0.34);
          continue;
        }
        if (i === 0) continue;
        if (step.$.sweep === 2 && (moving.$[i].size > 0.05 || moving.$[i].size < 0.026 || cleared >= 6)) continue;
        cleared += 1;
        const from = moving.$[i].position / step.$.bag.half;
        const kick = d.vec2f(randf.sample() - 0.5, randf.sample() - 0.5);
        moving.$[i].state = THROWN;
        moving.$[i].age = 0;
        moving.$[i].spin = (randf.sample() - 0.5) * 14;
        moving.$[i].velocity =
          from * d.vec2f(3.4, 2.6) * (0.7 + randf.sample()) + kick * 1.6 + d.vec2f(0, -1.1);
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
          born.angle = 0;
          born.size = 0.03;
          born.goal = 0.15;
          born.state = PACKED;
        } else {
          holding.$[0] = slot;
        }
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
    if (gid.x < 2 + KINDS.length) std.atomicStore(counting.$[gid.x], 0);
  });

  const list = root.createComputePipeline({ compute: listKernel });
  const field = root.createComputePipeline({ compute: fieldKernel });
  const move = root.createComputePipeline({ compute: moveKernel });
  const birth = root.createComputePipeline({ compute: birthKernel });
  const wipe = root.createComputePipeline({ compute: wipeKernel });

  // The first file is Other, which never leaves
  items.patch({
    0: {
      position: d.vec2f(0.42, 0.06),
      size: 0.16,
      goal: 0.23,
      kind: OTHER,
      state: PACKED,
      seed: 0.3,
    },
  });

  let cells = d.vec2u(1, 1);
  let tileTotal = 1;

  return {
    step,
    items: still,
    hand: hand.as('readonly'),
    nearest,
    topmost,
    aloft,
    counts: read,

    /** Lays the grids over a case of `half` size and a screen from `from` to `to`, in world units. */
    fit(half: d.v2f, from: d.v2f, to: d.v2f) {
      const width = to.x - from.x;
      const height = to.y - from.y;
      let tile = TILE;
      while (Math.ceil(width / tile) * Math.ceil(height / tile) > MAX_TILES) tile *= 1.1;
      const across = d.vec2u(Math.ceil(width / tile), Math.ceil(height / tile));
      tileTotal = across.x * across.y;
      const reach = d.vec2f(half.x + MARGIN, half.y + MARGIN);
      cells = d.vec2u(Math.ceil((reach.x * 2) / CELL), Math.ceil((reach.y * 2) / CELL));
      step.patch({
        tile,
        tileOrigin: from,
        tileCount: across,
        cellOrigin: d.vec2f(-reach.x, -reach.y),
        cellCount: cells,
      });
    },

    /** Lists, measures, moves and adds files, in a compute pass the caller opened. */
    advance(pass: TgpuComputePass) {
      pass.setPipeline(wipe);
      pass.dispatchWorkgroups(Math.ceil(MAX_BLOCKS / 64));
      pass.setPipeline(list);
      pass.dispatchWorkgroups(Math.ceil(tileTotal / 64));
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
