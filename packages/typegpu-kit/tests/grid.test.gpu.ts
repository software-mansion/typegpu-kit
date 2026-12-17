import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { describe, expect, it } from 'vitest';
import * as grid from '../src/grid.ts';

const Item = d.struct({ position: d.vec3f, id: d.u32 });

type Binning = NonNullable<grid.Options<d.U32>['binning']>;
const BINNINGS = [
  ['counting', grid.counting],
  ['radix', grid.radix],
] as const;

const LOW = d.vec3f(-4, 0, -3);
const SIZE = d.vec3f(8, 4, 6);
const SIGHT = 1;
const WORKGROUP = 64;

/** A point moved well outside the box. */
const away = (point: d.v3f) => d.vec3f(point.x + 30, point.y - 10, point.z + 20);

/** Every seventh slot is empty. */
const alive = (i: number) => {
  'use gpu';
  return i % 7 !== 0;
};

const everyone = () => {
  'use gpu';
  return true;
};

/** Points spread evenly through the box, from a seeded generator so that a failure repeats. */
function scatter(count: number, size = SIZE) {
  let state = 7;
  const next = () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 2 ** 32;
  };
  return Array.from({ length: count }, () =>
    d.vec3f(LOW.x + next() * size.x, LOW.y + next() * size.y, LOW.z + next() * size.z),
  );
}

/** Counts the points within sight of `point` whose slots pass `keep`. */
const within = (points: readonly d.v3f[], point: d.v3f, keep: (j: number) => boolean = alive) =>
  points.filter(
    (other, j) =>
      keep(j) &&
      (other.x - point.x) ** 2 + (other.y - point.y) ** 2 + (other.z - point.z) ** 2 <=
        SIGHT * SIGHT,
  ).length;

interface Extra {
  binning?: Binning;
  blocks?: boolean;
  margin?: number;
  size?: d.v3f;
  alive?: (i: number) => boolean;
  span?: () => number;
}

/** A grid of `d.u32` slots over `points` in a storage buffer. */
function cellsOf(root: TgpuRoot, points: readonly d.v3f[], extra: Extra = {}) {
  const placed = root.createBuffer(d.arrayOf(d.vec3f, points.length), points).$usage('storage');
  const read = placed.as('readonly');
  const cells = grid.create(root, {
    capacity: points.length,
    low: LOW,
    size: SIZE,
    sight: SIGHT,
    item: d.u32,
    alive,
    position: (i) => {
      'use gpu';
      return d.vec3f(read.$[i]);
    },
    itemOf: (i) => {
      'use gpu';
      return d.u32(i);
    },
    ...extra,
  });
  return { cells, placed, read };
}

type Points = ReturnType<typeof cellsOf>['read'];

/** Counts, from each query, the points within sight and the rows its walk visits. */
function counter(
  root: TgpuRoot,
  cells: grid.Grid<d.U32>,
  points: Points,
  queries: Points,
  length: number,
) {
  const seen = root.createBuffer(d.arrayOf(d.u32, length)).$usage('storage');
  const rows = root.createBuffer(d.arrayOf(d.u32, length)).$usage('storage');
  const seeing = seen.as('mutable');
  const visiting = rows.as('mutable');
  const probe = tgpu.computeFn({
    workgroupSize: [WORKGROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const q = gid.x;
    if (q >= length) return;
    const point = d.vec3f(queries.$[q]);
    let found = d.u32(0);
    let visited = d.u32(0);
    const from = cells.around(point);
    for (let r = d.u32(0); r < grid.RANGES; r++) {
      const range = cells.range(from, r);
      visited += range.count;
      for (let j = d.u32(0); j < range.count; j++) {
        const offset = points.$[cells.slotAt(cells.index(range, j))] - point;
        if (std.dot(offset, offset) <= SIGHT * SIGHT) found++;
      }
    }
    seeing.$[q] = found;
    visiting.$[q] = visited;
  });
  const pipeline = root.pipe(cells.inject()).createComputePipeline({ compute: probe });
  return {
    record(pass: TgpuComputePass) {
      pass.setPipeline(pipeline);
      pass.dispatchWorkgroups(Math.ceil(length / WORKGROUP));
    },
    read: async () => ({ seen: await seen.read(), rows: await rows.read() }),
  };
}

function sortAnd(
  root: TgpuRoot,
  cells: { sort(pass: TgpuComputePass): void },
  ...then: ((pass: TgpuComputePass) => void)[]
) {
  const encoder = root.createCommandEncoder();
  const pass = encoder.beginComputePass();
  cells.sort(pass);
  for (const record of then) record(pass);
  pass.end();
  encoder.submit();
}

/**
 * Sorts `count` scattered items into a grid, then walks it from each alive one, stopping after
 * `cap` neighbours within sight. Reads back how many each found, the mean offset to them, whether
 * the walk met the item itself in its first row, and how many neighbours `slot` misnamed.
 */
async function walk(count: number, cap: number, binning: Binning = grid.counting) {
  const root = await gpuRoot();
  const points = scatter(count);
  const read = root
    .createBuffer(d.arrayOf(d.vec3f, count), points)
    .$usage('storage')
    .as('readonly');
  const cells = grid.create(root, {
    capacity: count,
    low: LOW,
    size: SIZE,
    sight: SIGHT,
    item: Item,
    binning,
    alive,
    position: (i) => {
      'use gpu';
      return d.vec3f(read.$[i]);
    },
    itemOf: (i) => {
      'use gpu';
      return Item({ position: read.$[i], id: d.u32(i) });
    },
  });
  const found = root.createBuffer(d.arrayOf(d.u32, count)).$usage('storage');
  const home = root.createBuffer(d.arrayOf(d.u32, count)).$usage('storage');
  const drift = root.createBuffer(d.arrayOf(d.vec3f, count)).$usage('storage');
  const wrong = root.createBuffer(d.arrayOf(d.u32, count)).$usage('storage');
  const finding = found.as('mutable');
  const homing = home.as('mutable');
  const drifting = drift.as('mutable');
  const misnaming = wrong.as('mutable');
  const probe = tgpu.computeFn({
    workgroupSize: [WORKGROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const i = gid.x;
    if (i >= count || !alive(i)) return;
    const position = d.vec3f(read.$[i]);
    randf.seed2(d.vec2f(d.f32(i), 0.5));
    let seen = d.u32(0);
    let offsets = d.vec3f();
    let atHome = d.u32(0);
    let misnamed = d.u32(0);
    const from = cells.walk(position);
    for (let r = d.u32(0); r < grid.RANGES && seen < cap; r++) {
      const range = cells.range(from, r);
      for (let j = d.u32(0); j < range.count && seen < cap; j++) {
        const other = cells.neighbour(range, j);
        if (cells.slot(range, j) !== other.id) misnamed++;
        if (other.id === i) {
          if (r === 0) atHome = 1;
          continue;
        }
        const offset = other.position - position;
        if (std.dot(offset, offset) > SIGHT * SIGHT) continue;
        seen++;
        offsets += offset;
      }
    }
    finding.$[i] = seen;
    homing.$[i] = atHome;
    drifting.$[i] = offsets / std.max(d.f32(seen), 1);
    misnaming.$[i] = misnamed;
  });
  const pipeline = root.pipe(cells.inject()).createComputePipeline({ compute: probe });
  await cells.initAsync();
  sortAnd(root, cells, (pass) => {
    pass.setPipeline(pipeline);
    pass.dispatchWorkgroups(Math.ceil(count / WORKGROUP));
  });
  const [counts, offsets, atHome, misnamed] = await Promise.all([
    found.read(),
    drift.read(),
    home.read(),
    wrong.read(),
  ]);
  root.destroy();
  return { points, counts, offsets, atHome, misnamed };
}

type Offset = readonly [x: number, y: number, z: number];

/** The mean of each alive item's mean offset to the neighbours its walk found. */
function meanDrift(offsets: readonly Offset[]) {
  const alives = offsets.filter((_, i) => alive(i));
  return [0, 1, 2].map(
    (axis) => alives.reduce((sum, offset) => sum + offset[axis], 0) / alives.length,
  );
}

/**
 * A walk from the corner on the CPU: cells from -1 to +1 along z, then y, then x, stopping after
 * `cap` neighbours within sight.
 */
function cornerFirst(points: readonly d.v3f[], cap: number): Offset[] {
  const dims = [SIZE.x, SIZE.y, SIZE.z].map((side) => Math.ceil(side / SIGHT));
  const cellOf = (p: d.v3f) =>
    [p.x - LOW.x, p.y - LOW.y, p.z - LOW.z].map((offset, axis) =>
      Math.min(Math.max(Math.floor(offset / SIGHT), 0), dims[axis] - 1),
    );
  const cells = new Map<string, number[]>();
  points.forEach((point, i) => {
    if (!alive(i)) return;
    const key = cellOf(point).join();
    cells.set(key, [...(cells.get(key) ?? []), i]);
  });
  return points.map((point, i) => {
    const [x, y, z] = cellOf(point) as [number, number, number];
    const sum = [0, 0, 0];
    let seen = 0;
    for (let dz = -1; dz <= 1; dz++) {
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          for (const j of cells.get([x + dx, y + dy, z + dz].join()) ?? []) {
            const offset = [points[j].x - point.x, points[j].y - point.y, points[j].z - point.z];
            const distance2 = offset.reduce((total, value) => total + value * value, 0);
            if (j === i || distance2 > SIGHT * SIGHT || seen >= cap) continue;
            seen++;
            offset.forEach((value, axis) => (sum[axis] += value));
          }
        }
      }
    }
    return [sum[0] / Math.max(seen, 1), sum[1] / Math.max(seen, 1), sum[2] / Math.max(seen, 1)];
  });
}

describe.each(BINNINGS)('neighbour grid, %s', (_name, binning) => {
  it('finds every alive neighbour within sight, starts at the home row, and names its slot', async () => {
    const count = 1500;
    const { points, counts, atHome, misnamed } = await walk(count, count, binning);
    const expected = points.map((point, i) =>
      alive(i) ? within(points, point, (j) => j !== i && alive(j)) : 0,
    );
    expect(counts).toEqual(expected);
    expect(atHome).toEqual(points.map((_, i) => (alive(i) ? 1 : 0)));
    expect(misnamed.every((each) => each === 0)).toBe(true);
  });

  it('finds from any point, inside the box or out, every alive item within sight', async () => {
    const root = await gpuRoot();
    const count = 800;
    const points = scatter(count);
    const { cells, read } = cellsOf(root, points, { binning });
    // Queries where no item stands, a few past the box's edges.
    const queries = scatter(count + 200)
      .slice(count)
      .map((point, i) =>
        i % 5 === 0 ? d.vec3f(point.x * 1.2, point.y - 0.5, point.z * 1.2) : point,
      );
    const asked = root
      .createBuffer(d.arrayOf(d.vec3f, queries.length), queries)
      .$usage('storage')
      .as('readonly');
    const counting = counter(root, cells, read, asked, queries.length);
    sortAnd(root, cells, counting.record);
    const { seen } = await counting.read();
    root.destroy();
    const expected = queries.map((point) => within(points, point));
    expect(seen).toEqual(expected);
    expect(expected.filter((each) => each > 0).length).toBeGreaterThan(queries.length / 2);
  });

  it('sorts a dense list by source position and publishes original slots and copies', async () => {
    const root = await gpuRoot();
    const length = root.createUniform(d.u32, 3);
    const slots = root.createReadonly(d.arrayOf(d.u32, 4), [101, 9, 55, 404]);
    const cells = grid.create(root, {
      list: {
        capacity: 4,
        count: () => {
          'use gpu';
          return length.$;
        },
        slot: (i) => {
          'use gpu';
          return slots.$[i];
        },
      },
      low: d.vec3f(),
      size: d.vec3f(128, 1, 1),
      sight: 1,
      binning,
      position: (i) => {
        'use gpu';
        return d.vec3f(d.f32(i), 0, 0);
      },
      item: d.u32,
      itemOf: (i) => {
        'use gpu';
        return i + 1;
      },
    });
    const output = root.createMutable(d.arrayOf(d.vec2u, 4));
    const read = root.createComputePipeline({
      compute: tgpu.computeFn({
        workgroupSize: [cells.sorted.workgroupSize],
        in: { gid: d.builtin.globalInvocationId },
      })(({ gid }) => {
        'use gpu';
        if (gid.x === 0) output.$[3] = d.vec2u(cells.sorted.count(), 0);
        if (gid.x >= cells.sorted.count()) return;
        output.$[gid.x] = d.vec2u(cells.sorted.slot(gid.x), cells.neighbourAt(gid.x));
      }),
    });
    for (const n of [3, 0, 2]) {
      length.write(n);
      sortAnd(root, cells, (pass) => {
        pass.setPipeline(read);
        cells.sorted.dispatch(pass);
      });
      const result = await output.read();
      const expected = [101, 9, 55].slice(0, n).toSorted((a, b) => a - b);
      expect(result[3].x).toBe(n);
      expect(result.slice(0, n).map((v) => [v.x, v.y])).toEqual(expected.map((i) => [i, i + 1]));
    }
    root.destroy();
  });

  it('covers the box it moves to, sorted again', async () => {
    const root = await gpuRoot();
    const count = 400;
    const points = scatter(count).map(away);
    const { cells, read } = cellsOf(root, points, { binning, alive: everyone });
    const counting = counter(root, cells, read, read, count);
    const expected = points.map((point) => within(points, point, () => true));
    // Outside the box every item counts as in its corner cell, so each walk visits them all.
    sortAnd(root, cells, counting.record);
    const outside = await counting.read();
    expect(outside.seen).toEqual(expected);
    expect(outside.rows.every((each) => each === count)).toBe(true);
    cells.move(away(LOW));
    sortAnd(root, cells, counting.record);
    const inside = await counting.read();
    expect(inside.seen).toEqual(expected);
    expect(Math.max(...inside.rows)).toBeLessThan(count / 4);
    root.destroy();
  });

  it('sorts again after items move and die and the span changes, emptying what the last sort placed', async () => {
    const root = await gpuRoot();
    const count = 1200;
    // Lines of 100 cells take a counting reserve more than one workgroup's width
    const long = d.vec3f(100, SIZE.y, SIZE.z);
    const first = scatter(count, long);
    // Most items move across the box; one in three dies
    const second = scatter(2 * count, long).slice(count);
    // One in `x` dies, and none from `y` on
    const lives = root.createBuffer(d.vec2u, d.vec2u(3, count)).$usage('uniform');
    const living = lives.as('uniform');
    let span = count;
    const { cells, placed, read } = cellsOf(root, first, {
      binning,
      size: long,
      blocks: true,
      span: () => span,
      alive: (i) => {
        'use gpu';
        return i % living.$.x !== 0 && i < living.$.y;
      },
    });
    const counting = counter(root, cells, read, read, count);
    const order = root.createBuffer(d.arrayOf(d.vec2u, count)).$usage('storage');
    const tally = root.createBuffer(d.arrayOf(d.atomic(d.u32), 2)).$usage('storage');
    const ordering = order.as('mutable');
    const tallying = tally.as('mutable');
    const walking = root.pipe(cells.inject());
    // Over sorted items: each index's slot and copy
    const lister = walking.createComputePipeline({
      compute: tgpu.computeFn({
        workgroupSize: [grid.WORKGROUP],
        in: { gid: d.builtin.globalInvocationId },
      })(({ gid }) => {
        'use gpu';
        const k = gid.x;
        if (k >= cells.count()) return;
        ordering.$[k] = d.vec2u(cells.slotAt(k), cells.neighbourAt(k));
      }),
    });
    // One workgroup per block holding items: those that hold items, and the blocks
    const blocker = walking.createComputePipeline({
      compute: tgpu.computeFn({ workgroupSize: [1], in: { wid: d.builtin.workgroupId } })(
        ({ wid }) => {
          'use gpu';
          if (cells.holds(cells.block(wid.x))) std.atomicAdd(tallying.$[0], 1);
          std.atomicAdd(tallying.$[1], 1);
        },
      ),
    });

    const step = async (points: readonly d.v3f[], every: number, until: number) => {
      span = until;
      placed.write(points);
      lives.write(d.vec2u(every, until));
      tally.write([0, 0]);
      sortAnd(root, cells, counting.record, (pass) => {
        pass.setPipeline(lister);
        cells.dispatch(pass);
        pass.setPipeline(blocker);
        cells.dispatchBlocks(pass);
      });
      const live = Array.from({ length: until }, (_slot, i) => i).filter((i) => i % every !== 0);
      const keep = (j: number) => j % every !== 0 && j < until;
      const [{ seen }, sorted, [holding, blocks]] = await Promise.all([
        counting.read(),
        order.read(),
        tally.read(),
      ]);
      expect(seen).toEqual(points.map((point) => within(points, point, keep)));
      const slots = sorted.slice(0, live.length);
      expect(slots.every(({ x, y }) => x === y)).toBe(true);
      expect(slots.map(({ x }) => x).toSorted((a, b) => a - b)).toEqual(live);
      const occupied = new Set(
        live.map((i) =>
          [points[i].x - LOW.x, points[i].y - LOW.y, points[i].z - LOW.z]
            .map((offset) => Math.floor(Math.floor(offset / SIGHT) / grid.BLOCK))
            .join(),
        ),
      );
      expect([blocks, holding]).toEqual([occupied.size, occupied.size]);
    };

    await step(first, 7, count);
    await step(second, 3, 500);
    await step(first, 7, count);
    // A sort never submitted leaves the keys of the one before it to the next
    const lost = root.createCommandEncoder().beginComputePass();
    span = 0;
    cells.sort(lost);
    lost.end();
    await step(first, 7, 0);
    await step(second, 3, 100);
    root.destroy();
  });
});

it('dispatches over every block within its margin of one holding items, once each', async () => {
  const root = await gpuRoot();
  // 16 × 4 × 12 cells are 4 × 1 × 3 blocks; two items hold blocks (0, 0, 0) and (3, 0, 2)
  const points = [d.vec3f(-3.5, 0.5, -2.5), d.vec3f(11.5, 0.5, 8.5)];
  const { cells } = cellsOf(root, points, {
    size: d.vec3f(16, 4, 12),
    blocks: true,
    margin: 1,
    alive: everyone,
  });
  const seen = root.createBuffer(d.arrayOf(d.atomic(d.u32), 12)).$usage('storage');
  const seeing = seen.as('mutable');
  const visit = tgpu.computeFn({ workgroupSize: [1], in: { wid: d.builtin.workgroupId } })(({
    wid,
  }) => {
    'use gpu';
    const block = cells.block(wid.x);
    const index = d.u32(block.x + 4 * block.z);
    std.atomicAdd(seeing.$[index], std.select(d.u32(1), d.u32(100), cells.holds(block)));
  });
  const visiting = root.pipe(cells.inject()).createComputePipeline({ compute: visit });
  for (let sort = 0; sort < 2; sort++) {
    sortAnd(root, cells, (pass) => {
      pass.setPipeline(visiting);
      cells.dispatchBlocks(pass);
    });
  }
  // Rows of z: each block once a sort, a held one counting 100
  expect(await seen.read()).toEqual([200, 2, 0, 0, 2, 2, 2, 2, 0, 0, 2, 200]);
  root.destroy();
});

// A school packs tighter than this around food. Stopping after 16, a walk from the corner sees the
// cells at -x, -y and -z first, so the neighbours it averages lie that way and steer it there.
it('drifts no way when a walk stops early in a dense pack, as a corner-first walk does', async () => {
  const cap = 16;
  const { points, counts, offsets } = await walk(6000, cap);
  expect(Math.min(...counts.filter((_, i) => alive(i)))).toBeGreaterThan(cap / 2);
  const walked = offsets.map(({ x, y, z }): Offset => [x, y, z]);
  for (const axis of meanDrift(walked)) expect(Math.abs(axis)).toBeLessThan(0.02);
  for (const axis of meanDrift(cornerFirst(points, cap))) expect(axis).toBeLessThan(-0.1);
});
