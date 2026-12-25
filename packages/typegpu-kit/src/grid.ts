/**
 * Sorts items into a neighbour grid each step. Kernels find neighbours by visiting nearby cells
 * instead of every item.
 *
 * @module
 */

import { randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import * as pipelines from './pipelines.ts';
import { checkDispatch, checkStorage } from './inject.ts';
import type { Group } from './lists.ts';
import * as rows from './rows.ts';
import * as workgroup from './workgroup.ts';

/**
 * Records the home cell of a walk and its direction along each axis, either 1 or -1. An x direction
 * of 0 reads each range in sorted order.
 */
export const Walk = d.struct({ home: d.vec3i, turn: d.vec3i });
export type Walk = d.Infer<typeof Walk>;

/**
 * Describes three adjacent cells along x as `count` items beginning at `first` in sorted order. A
 * walk starts at one end of the middle cell, given by `start`. It visits items forwards or `back`,
 * wrapping around the range.
 */
export const Range = d.struct({ first: d.u32, count: d.u32, start: d.u32, back: d.u32 });
export type Range = d.Infer<typeof Range>;

/** Counts the ranges in a walk, the home range and its eight neighbours. */
export const RANGES = 9;

/**
 * Names the items near a point as ranges of indices, and maps each index to a slot. A grid's
 * `candidates` gives one, and a lighting's `points.candidates` takes one, a grid's or your
 * own. The ranges must hold every item that reaches the point. A slot that appears twice counts
 * twice.
 */
export interface Candidates {
  /** Gives the number of ranges per point, an integer of at least 1. Shaders fix it as they compile. */
  readonly ranges: number;
  /**
   * Returns range `r` around `position` from a `'use gpu'` function: `count` indices from
   * `first`. Attach the fills of your own with `pipe`; a grid's has them piped in.
   */
  readonly range: (
    position: d.v3f,
    r: number,
  ) => { readonly first: number; readonly count: number };
  /**
   * Maps an index to the slot it names, from a `'use gpu'` function. Attach the fills of your
   * own with `pipe`; a grid's has them piped in.
   */
  readonly slot: (index: number) => number;
}

const sortedIndex = (of: Range, j: number) => {
  'use gpu';
  // start < count and j < count, so one subtraction wraps it
  let k = of.start + d.u32(j);
  if (of.back === 1) k = of.start + of.count - d.u32(j);
  if (k >= of.count) k -= of.count;
  return of.first + k;
};

const Box = d.struct({ low: d.vec3f });

const noItems = (): never => {
  throw new Error('This grid keeps no items to read. Create it with `item` and `itemOf`.');
};

/** Takes `itemOf` only beside `item`. */
export type Options<T extends d.AnyWgslData> = GridOptions &
  (
    | ({
        /**
         * Defines the data a walk reads for each item. `sort` copies it so kernels can move the
         * original items while walking. Default none: the grid keeps no copies, and a walk reads
         * slots with `slot`.
         */
        readonly item: T;
        /**
         * Returns what a walk reads of item `i`, as a value of `item`. Needs `item`. Default none.
         * @gpu
         */
        readonly itemOf: (i: number) => d.Infer<T>;
      } & ([T] extends [never] ? never : unknown))
    | { readonly item?: never; readonly itemOf?: never }
  );

interface GridOptions {
  /**
   * Sets the initial lower corner of the grid box. `move` changes it. Items outside the box belong
   * to the nearest cell.
   */
  readonly low: d.v3f;
  /**
   * Sets the box extent along x, y and z for the lifetime of the grid. A side within a thousandth
   * of a cell of a whole number of cells takes that number.
   */
  readonly size: d.v3f;
  /** Sets the cell side length. A walk finds every item within this distance. */
  readonly sight: number;
  /** Returns the position of item `i`. @gpu */
  readonly position: (i: number) => d.v3f;
}

export interface Grid<T extends d.AnyWgslData> extends Disposable {
  /**
   * Holds the source's rows in cell order after each sort, for `rows.each`, a dispatch or lists.
   * Entries are the sorted indices that `index` returns.
   */
  readonly sorted: Group;
  /** Starts a walk at `point` with random directions from `randf`. Seed `randf` first. */
  readonly walk: (point: d.v3f) => Walk;
  /**
   * Starts a walk at `point` with fixed directions and no random samples, reading each range in
   * sorted order. Use it when a shader visits every item in the nearby ranges, such as for point
   * lights in a fragment shader or a fluid's density. Neighbouring items then read nearby memory.
   */
  readonly around: (point: d.v3f) => Walk;
  /**
   * Returns range `r` of `RANGES`. Range 0 is the home range. Other ranges offset y and z by 0, 1
   * or -1 cells, using the directions chosen by the walk. Ranges outside the grid are empty.
   */
  readonly range: (from: Walk, r: number) => Range;
  /** Returns the sorted index of item `j` in a range. `j` must be below the range's `count`. */
  readonly index: (of: Range, j: number) => number;
  /**
   * Returns item `j` in a range as a value of `item`. `j` must be below the range's `count`. A
   * grid without `item` has none to read.
   */
  readonly neighbour: (of: Range, j: number) => d.Infer<T>;
  /**
   * Returns the original slot of item `j` in a range, whose data came from `itemOf(i)`. Use it to
   * act on that item or skip the walker itself. Binds a third storage buffer in addition to the
   * two used by a walk.
   */
  readonly slot: (of: Range, j: number) => number;
  /** Returns the item at sorted index `index` as a value of `item`. */
  readonly neighbourAt: (index: number) => d.Infer<T>;
  /**
   * Names the ranges near a point, for a lighting's `points.candidates` when the items are lights
   * and `sight` covers every light range.
   */
  readonly candidates: Candidates;
  /** Compiles the grid pipelines. Calling it is optional. */
  initAsync(compile?: pipelines.Compile): Promise<void>;
  /** Sorts live items into cells and copies their `itemOf` data, if any. Record before a walk. */
  sort(pass: TgpuComputePass): void;
  /**
   * Moves the box origin to `low` without changing size or sight. The next submission sees this
   * origin throughout, so sort again before the next walk.
   */
  move(low: d.v3f): void;
  /** Destroys its buffers. */
  destroy(): void;
}

/**
 * Creates a grid that sorts items by cell so kernels can find nearby items. Walks visit the home
 * cell first and choose directions at random, for boids, crowds or collisions. Throws unless
 * `sight` is above 0, and when the capacity, 64 to a workgroup, needs more than the device's
 * `maxComputeWorkgroupsPerDimension` workgroups.
 *
 * It counts the items of each cell with atomics, scans each line of cells along x that holds items
 * in one workgroup, and places the items. Its cost follows the span and the lines holding items,
 * not the box. Items of one cell land in any order.
 *
 * @injects member `walk`, `around`, `range`, `neighbour`, `slot`, `neighbourAt` and `sorted`,
 * which read its own buffers in any pipeline
 * @binds 1 uniform: `walk` or `around`, the box
 * @binds 2 storage: `range` and `neighbour` or `neighbourAt`, each cell's sorted range and each item's copy
 * @binds 1 storage: `slot` or `sorted.slot`, the sorted slots
 * @binds 1 storage: `sorted.count`, the sorted count
 * @owns 6 or 7 buffers, 5 pipelines: each cell's sorted range, the counts, the lines holding items,
 * the dispatches, the sorted slots and the box, and with `item` each item's copy in sorted order
 * @records `sort` in a compute pass each step, before the kernels that walk
 * @param source the rows to sort, such as a table's `live()`, a list's group or `{ capacity }`
 * @param options.sight the cell side length. A walk finds every item within this distance
 * @param options.position carries the fills of what it reads, as `itemOf` does
 * @returns a grid you sort each step and destroy
 */
export function create<T extends d.AnyWgslData = never>(
  root: TgpuRoot,
  source: rows.Live,
  options: Options<T>,
): Grid<T> {
  const { low, size, sight, item, position, itemOf } = options;
  const { capacity } = source;
  if (!(sight > 0)) throw new RangeError(`grid.create: \`sight\` must be above 0, got ${sight}.`);

  // `size` arrives as f32, so 25.6 / 0.2 lands just above 128
  const across = (side: number) => Math.max(1, Math.ceil(side / sight - 1e-3));
  const dims = d.vec3u(across(size.x), across(size.y), across(size.z));
  const line = dims.x;
  const lines = dims.y * dims.z;
  const cells = line * lines;

  /** Counts this sort's items, then holds where each cell's next one goes. */
  const Tally = d
    .struct({
      items: d.atomic(d.u32),
      placed: d.atomic(d.u32),
      listed: d.atomic(d.u32),
      claimed: d.arrayOf(d.atomic(d.u32), lines),
      cells: d.arrayOf(d.atomic(d.u32), cells),
    })
    .$name('Tally');
  checkDispatch(root, 'grid.create', 'capacity', capacity, rows.WORKGROUP);
  checkDispatch(root, 'grid.create', 'occupied lines', Math.min(capacity, lines), 1);
  checkStorage(root, 'grid.create', 'the cell ranges', cells * 8);
  checkStorage(root, 'grid.create', 'the cell counts', d.sizeOf(Tally));
  if (item)
    checkStorage(root, 'grid.create', 'the item copies', d.sizeOf(d.arrayOf(item, capacity)));

  // Each cell's range: its first sorted index and one past its last, equal when empty
  const ranges = root.createBuffer(d.arrayOf(d.vec2u, cells)).$usage('storage');
  const tally = root.createBuffer(Tally).$usage('storage');
  const list = root.createBuffer(d.arrayOf(d.u32, lines)).$usage('storage');
  // The dispatch over lines holding items, the dispatch over sorted items, then their count
  const header = root
    .createBuffer(d.arrayOf(d.u32, 7), [0, 1, 1, 0, 1, 1, 0])
    .$usage('storage', 'indirect');
  const slots = root.createBuffer(d.arrayOf(d.u32, capacity)).$usage('storage');
  // TypeGPU cannot check a caller-selected schema here, so expose the copied data as `T` only at
  // the return
  const shown: d.AnyWgslData = item ?? d.u32;
  const seen = item && root.createBuffer(d.arrayOf(shown, capacity)).$usage('storage');

  const box = root.createUniform(Box, { low });
  const rangesIn = ranges.as('readonly');
  const rangesOut = ranges.as('mutable');
  const tallying = tally.as('mutable');
  const listIn = list.as('readonly');
  const listOut = list.as('mutable');
  const headerIn = header.as('readonly');
  const headerOut = header.as('mutable');
  const slotsIn = slots.as('readonly');
  const slotsOut = slots.as('mutable');
  const seenOut = seen?.as('mutable');
  const neighbours = tgpu.accessor(d.arrayOf(shown), seen?.as('readonly') ?? noItems);

  const cellOf = (point: d.v3f) => {
    'use gpu';
    const cell = std.floor((point - box.$.low) / sight);
    return d.vec3i(std.clamp(cell, d.vec3f(), d.vec3f(dims) - 1));
  };

  // Keys run along x, then y, then z, so a row of cells along x is one line
  const keyOf = (cell: d.v3i) => {
    'use gpu';
    const at = d.vec3u(cell);
    return at.x + dims.x * (at.y + dims.y * at.z);
  };

  // One workgroup per line, each thread taking consecutive cells
  const per = Math.ceil(line / rows.WORKGROUP);
  const inLine = tgpu.computeFn({
    workgroupSize: [rows.WORKGROUP],
    in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex },
  });

  // Empties the lines the last sort listed, so no pass covers every cell
  const clearing = root.createComputePipeline({
    compute: inLine(({ wid, lid }) => {
      'use gpu';
      const at = listIn.$[wid.x];
      if (lid === 0) std.atomicStore(tallying.$.claimed[at], 0);
      for (let c = lid * per; c < std.min((lid + 1) * per, line); c++) {
        rangesOut.$[at * line + c] = d.vec2u();
        std.atomicStore(tallying.$.cells[at * line + c], 0);
      }
    }),
  });

  const counting = rows.each(root, source, (i) => {
    'use gpu';
    const cell = keyOf(cellOf(position(i)));
    std.atomicAdd(tallying.$.cells[cell], 1);
    std.atomicAdd(tallying.$.items, 1);
    const at = std.intdiv(cell, d.u32(line));
    if (std.atomicLoad(tallying.$.claimed[at]) === 0) {
      if (std.atomicExchange(tallying.$.claimed[at], 1) === 0) {
        listOut.$[std.atomicAdd(tallying.$.listed, 1)] = at;
      }
    }
  });

  const sizing = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      const items = std.atomicExchange(tallying.$.items, 0);
      headerOut.$[0] = std.atomicExchange(tallying.$.listed, 0);
      headerOut.$[3] = std.intdiv(items + (rows.WORKGROUP - 1), d.u32(rows.WORKGROUP));
      headerOut.$[6] = items;
      std.atomicStore(tallying.$.placed, 0);
    }),
  });

  // Reserves one range of sorted indices for each line, and places its cells in x order
  const prefix = workgroup.scan(workgroup.sum(d.u32), rows.WORKGROUP);
  const base = tgpu.workgroupVar(d.u32);
  const reserving = root.createComputePipeline({
    compute: inLine(({ wid, lid }) => {
      'use gpu';
      const from = listIn.$[wid.x] * line;
      const first = lid * per;
      const end = std.min(first + per, line);
      let mine = d.u32(0);
      for (let c = first; c < end; c++) mine += std.atomicLoad(tallying.$.cells[from + c]);
      const before = prefix(mine, lid);
      if (lid === rows.WORKGROUP - 1) base.$ = std.atomicAdd(tallying.$.placed, before + mine);
      let at = std.workgroupUniformLoad(base.$) + before;
      for (let c = first; c < end; c++) {
        const count = std.atomicExchange(tallying.$.cells[from + c], at);
        rangesOut.$[from + c] = d.vec2u(at, at + count);
        at += count;
      }
    }),
  });

  const placing = rows.each(root, source, (i) => {
    'use gpu';
    const at = std.atomicAdd(tallying.$.cells[keyOf(cellOf(position(i)))], 1);
    slotsOut.$[at] = i;
    if (seenOut !== undefined && itemOf !== undefined) seenOut.$[at] = itemOf(i);
  });

  const walk = (point: d.v3f) => {
    'use gpu';
    let turn = d.vec3i(1);
    if (randf.sample() < 0.5) turn.x = -1;
    if (randf.sample() < 0.5) turn.y = -1;
    if (randf.sample() < 0.5) turn.z = -1;

    return Walk({ home: cellOf(point), turn });
  };

  const around = (point: d.v3f) => {
    'use gpu';
    return Walk({ home: cellOf(point), turn: d.vec3i(0, 1, 1) });
  };

  const range = (from: Walk, r: number) => {
    'use gpu';
    const index = d.u32(r);
    const y = from.home.y + from.turn.y * (d.i32((index + 1) % 3) - 1);
    const z = from.home.z + from.turn.z * (d.i32((std.intdiv(index, d.u32(3)) + 1) % 3) - 1);
    if (y < 0 || z < 0 || y >= d.i32(dims.y) || z >= d.i32(dims.z)) return Range();

    // Cells of a line sort in x order, so three adjacent cells form one sorted range
    const left = std.max(from.home.x - 1, 0);
    const right = std.min(from.home.x + 1, d.i32(dims.x) - 1);
    const first = rangesIn.$[keyOf(d.vec3i(left, y, z))].x;
    const home = rangesIn.$[keyOf(d.vec3i(from.home.x, y, z))];
    const count = rangesIn.$[keyOf(d.vec3i(right, y, z))].y - first;
    if (count === 0) return Range();
    const before = home.x - first;

    // Visit the middle cell first, then follow the walk's x direction and wrap. A walk without an
    // x direction reads the range in sorted order
    let start = d.u32(0);
    let back = d.u32(0);
    if (from.turn.x > 0) start = before % count;
    if (from.turn.x < 0) {
      start = (before + (home.y - home.x) + count - 1) % count;
      back = 1;
    }

    return Range({ first, count, start, back });
  };

  const neighbourAt = (at: number) => {
    'use gpu';
    return std.copy(neighbours.$[at]) as d.Infer<T>;
  };
  const slotAt = (at: number) => {
    'use gpu';
    return slotsIn.$[at];
  };
  const rangeAround = (point: d.v3f, r: number) => {
    'use gpu';
    return range(around(point), r);
  };

  let sorted = false;
  const queue = root.device.queue;
  const boxGpu = root.unwrap(box.buffer);
  const moved = new Float32Array(3);
  const destroy = () => {
    for (const buffer of [ranges, tally, list, header, slots]) buffer.destroy();
    seen?.destroy();
  };

  return {
    sorted: {
      capacity,
      count: () => {
        'use gpu';
        return headerIn.$[6];
      },
      slot: slotAt,
      dispatch(pass) {
        if (!sorted) {
          throw new Error('The grid was never sorted. Record sort(pass) before dispatch.');
        }
        pass.dispatchWorkgroupsIndirect(header, 12);
      },
    },
    walk,
    around,
    range,
    index: sortedIndex,
    neighbour: (of, j) => {
      'use gpu';
      return neighbourAt(sortedIndex(of, j));
    },
    slot: (of, j) => {
      'use gpu';
      return slotAt(sortedIndex(of, j));
    },
    neighbourAt,
    candidates: { ranges: RANGES, range: rangeAround, slot: slotAt },

    initAsync: (compile = pipelines.compile) =>
      compile([clearing, counting, sizing, reserving, placing]),

    sort(pass) {
      sorted = true;
      pass.setPipeline(clearing);
      pass.dispatchWorkgroupsIndirect(header);
      counting.dispatch(pass);
      pass.setPipeline(sizing);
      pass.dispatchWorkgroups(1);
      pass.setPipeline(reserving);
      pass.dispatchWorkgroupsIndirect(header);
      placing.dispatch(pass);
    },

    move(to) {
      moved[0] = to.x;
      moved[1] = to.y;
      moved[2] = to.z;
      queue.writeBuffer(boxGpu, 0, moved);
    },

    destroy,
    [Symbol.dispose]: destroy,
  };
}
