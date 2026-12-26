import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { randf } from '@typegpu/noise';
import { d, std, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { expect, it } from 'vitest';
import * as grid from '../src/grid.ts';
import * as rows from '../src/rows.ts';

const Item = d.struct({ position: d.vec3f, id: d.u32 });

const LOW = d.vec3f(-4, 0, -3);
const SIZE = d.vec3f(8, 4, 6);
const SIGHT = 1;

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
  size?: d.v3f;
  alive?: (i: number) => boolean;
  span?: () => number;
}

/** A grid of `d.u32` slots over `points` in a storage buffer. */
function cellsOf(root: TgpuRoot, points: readonly d.v3f[], { size = SIZE, ...live }: Extra = {}) {
  const placed = root.createBuffer(d.arrayOf(d.vec3f, points.length), points).$usage('storage');
  const read = placed.as('readonly');
  const cells = grid.create(
    root,
    { capacity: points.length, alive, ...live },
    {
      low: LOW,
      size,
      sight: SIGHT,
      item: d.u32,
      position: (i) => {
        'use gpu';
        return d.vec3f(read.$[i]);
      },
      itemOf: (i) => {
        'use gpu';
        return d.u32(i);
      },
    },
  );
  return { cells, placed, read };
}

type Points = ReturnType<typeof cellsOf>['read'];

/** Counts, from each query, the points within sight and the items its walk visits. */
function counter(
  root: TgpuRoot,
  cells: grid.Grid<d.U32>,
  points: Points,
  queries: Points,
  length: number,
) {
  const seen = root.createBuffer(d.arrayOf(d.u32, length)).$usage('storage');
  const visits = root.createBuffer(d.arrayOf(d.u32, length)).$usage('storage');
  const seeing = seen.as('mutable');
  const visiting = visits.as('mutable');
  const probe = rows.each(root, { capacity: length }, (q) => {
    'use gpu';
    const point = d.vec3f(queries.$[q]);
    let found = d.u32(0);
    let visited = d.u32(0);
    const near = d.ref(cells.around(point));
    while (cells.next(near)) {
      visited++;
      const offset = points.$[cells.slot(near)] - point;
      if (std.dot(offset, offset) <= SIGHT * SIGHT) found++;
    }
    seeing.$[q] = found;
    visiting.$[q] = visited;
  });
  return {
    record: probe.dispatch,
    read: async () => ({ seen: await seen.read(), visits: await visits.read() }),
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
async function walk(count: number, cap: number) {
  const root = await gpuRoot();
  const points = scatter(count);
  const read = root
    .createBuffer(d.arrayOf(d.vec3f, count), points)
    .$usage('storage')
    .as('readonly');
  const live: rows.Live = { capacity: count, alive };
  const cells = grid.create(root, live, {
    low: LOW,
    size: SIZE,
    sight: SIGHT,
    item: Item,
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
  const probe = rows.each(root, live, (i) => {
    'use gpu';
    const position = d.vec3f(read.$[i]);
    randf.seed2(d.vec2f(d.f32(i), 0.5));
    let seen = d.u32(0);
    let offsets = d.vec3f();
    let atHome = d.u32(0);
    let misnamed = d.u32(0);
    const near = d.ref(cells.walk(position));
    while (seen < cap && cells.next(near)) {
      const other = cells.neighbour(near);
      if (cells.slot(near) !== other.id) misnamed++;
      if (other.id === i) {
        if (near.$.opened === 1) atHome = 1;
        continue;
      }
      const offset = other.position - position;
      if (std.dot(offset, offset) > SIGHT * SIGHT) continue;
      seen++;
      offsets += offset;
    }
    finding.$[i] = seen;
    homing.$[i] = atHome;
    drifting.$[i] = offsets / std.max(d.f32(seen), 1);
    misnaming.$[i] = misnamed;
  });
  await cells.initAsync();
  sortAnd(root, cells, probe.dispatch);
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

it('finds every alive neighbour within sight, starts at the home row, and names its slot', async () => {
  const count = 1500;
  const { points, counts, atHome, misnamed } = await walk(count, count);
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
  const { cells, read } = cellsOf(root, points);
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

it('reads only the lines a flat box has, and finds the same neighbours', async () => {
  const root = await gpuRoot();
  const found = [d.vec3f(8, 1, 6), d.vec3f(8, 4, 1), d.vec3f(8, 1, 1)].map(async (size) => {
    const points = scatter(600, size);
    const { cells, read } = cellsOf(root, points, { size });
    const counting = counter(root, cells, read, read, points.length);
    const { ranges, range } = cells.candidates;
    const total = root.createMutable(d.arrayOf(d.u32, points.length));
    const adding = rows.each(root, { capacity: points.length }, (i) => {
      'use gpu';
      for (let r = 0; r < ranges; r++) total.$[i] += d.u32(range(read.$[i], r).count);
    });
    sortAnd(root, cells, counting.record, adding.dispatch);
    const { seen, visits } = await counting.read();
    expect(seen).toEqual(points.map((point) => within(points, point)));
    expect(await total.read()).toEqual(visits);
    return ranges;
  });
  expect(await Promise.all(found)).toEqual([3, 3, 1]);
  root.destroy();
});

it('sorts a list by source position, and lists its slots and copies in turn', async () => {
  const root = await gpuRoot();
  const length = root.createUniform(d.u32, 3);
  const slots = root.createReadonly(d.arrayOf(d.u32, 4), [101, 9, 55, 404]);
  const list: rows.List = {
    capacity: 4,
    count: () => {
      'use gpu';
      return length.$;
    },
    slot: (i) => {
      'use gpu';
      return slots.$[i];
    },
  };
  const cells = grid.create(root, list, {
    low: d.vec3f(),
    size: d.vec3f(128, 1, 1),
    sight: 1,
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
  // The sorted entries, whose own slots `rows.each` would hand to its body
  const { count, dispatch } = cells.sorted;
  const read = rows.each(root, { capacity: 4, count, dispatch }, (k) => {
    'use gpu';
    output.$[k] = d.vec2u(cells.sorted.slot(k), cells.neighbourAt(k));
  });
  for (const n of [3, 0, 2]) {
    length.write(n);
    output.write(Array(4).fill(d.vec2u()));
    sortAnd(root, cells, read.dispatch);
    const expected = [101, 9, 55].slice(0, n).toSorted((a, b) => a - b);
    const result = (await output.read()).map((v) => [v.x, v.y]);
    expect(result.slice(0, n)).toEqual(expected.map((i) => [i, i + 1]));
    expect(result.slice(n)).toEqual(Array.from({ length: 4 - n }, () => [0, 0]));
  }
  root.destroy();
});

it('covers the box it moves to, sorted again', async () => {
  const root = await gpuRoot();
  const count = 400;
  const points = scatter(count).map(away);
  const { cells, read } = cellsOf(root, points, { alive: everyone });
  const counting = counter(root, cells, read, read, count);
  const expected = points.map((point) => within(points, point, () => true));
  // Outside the box every item counts as in its corner cell, so each walk visits them all.
  sortAnd(root, cells, counting.record);
  const outside = await counting.read();
  expect(outside.seen).toEqual(expected);
  expect(outside.visits.every((each) => each === count)).toBe(true);
  cells.move(away(LOW));
  sortAnd(root, cells, counting.record);
  const inside = await counting.read();
  expect(inside.seen).toEqual(expected);
  expect(Math.max(...inside.visits)).toBeLessThan(count / 4);
  root.destroy();
});

// A box 4 high scans all its 24 lines, and one 16 high only those that hold items. Items move and die
// and the span changes, so each sort has to empty what the last one placed.
it.each([4, 16])('sorts a box %i high again after items move and die', async (height) => {
  const root = await gpuRoot();
  const count = 1200;
  // Lines of 100 cells take a counting reserve more than one workgroup's width
  const long = d.vec3f(100, height, SIZE.z);
  const first = scatter(count, long);
  // Most items move across the box; one in three dies
  const second = scatter(2 * count, long).slice(count);
  // One in `x` dies, and none from `y` on
  const lives = root.createBuffer(d.vec2u, d.vec2u(3, count)).$usage('uniform');
  const living = lives.as('uniform');
  let span = count;
  const { cells, placed, read } = cellsOf(root, first, {
    size: long,
    span: () => span,
    alive: (i) => {
      'use gpu';
      return i % living.$.x !== 0 && i < living.$.y;
    },
  });
  const counting = counter(root, cells, read, read, count);
  const order = root.createBuffer(d.arrayOf(d.vec2u, count)).$usage('storage');
  const ordering = order.as('mutable');
  // Over sorted items: each index's slot and copy
  const { count: sorted, dispatch } = cells.sorted;
  const lister = rows.each(root, { capacity: count, count: sorted, dispatch }, (k) => {
    'use gpu';
    ordering.$[k] = d.vec2u(cells.sorted.slot(k), cells.neighbourAt(k));
  });

  const step = async (points: readonly d.v3f[], every: number, until: number) => {
    span = until;
    placed.write(points);
    lives.write(d.vec2u(every, until));
    sortAnd(root, cells, counting.record, lister.dispatch);
    const live = Array.from({ length: until }, (_slot, i) => i).filter((i) => i % every !== 0);
    const keep = (j: number) => j % every !== 0 && j < until;
    const [{ seen }, ordered] = await Promise.all([counting.read(), order.read()]);
    expect(seen).toEqual(points.map((point) => within(points, point, keep)));
    const slots = ordered.slice(0, live.length);
    expect(slots.every(({ x, y }) => x === y)).toBe(true);
    expect(slots.map(({ x }) => x).toSorted((a, b) => a - b)).toEqual(live);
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
