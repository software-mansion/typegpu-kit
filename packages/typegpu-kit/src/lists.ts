/**
 * Lists live slots by group on the GPU. Each frame, it writes one indirect draw and one indirect
 * dispatch per group. It accepts a table or any set of slots with a live test, or kernels that
 * list every lane or append from divergent branches.
 *
 * @module
 * @injects member `slot`, `instanceSlot` and `count`, which read its own buffers in any
 * pipeline
 * @binds 1 storage: `slot` or `instanceSlot`, the live slots
 * @binds 1 storage: `count` or `overflow`, the indirect draws
 * @binds 2 storage: `list` or `append`, the slots and their counts
 * @binds 3 storage: `finish`, the counts, draws and dispatches
 * @binds 1 storage: `reset`, the counts
 * @requires indirect-first-instance option `firstInstance: true` needs it; without it the
 * live lists throw
 * @owns 4 buffers, 2 pipelines: the live slots per group, their counts, the indirect draws and
 * the indirect dispatches. Append replaces the scan pipeline with a reset pipeline
 * @records `compact` after the table's flush, or `finish` after the kernels that `list` or `append`, then
 * `draw` or `dispatch` each group from it.
 */

import {
  d,
  std,
  tgpu,
  type IndirectFlag,
  type StorageFlag,
  type TgpuBuffer,
  type TgpuCommandEncoder,
  type TgpuComputePass,
  type TgpuRoot,
} from 'typegpu';
import { encoderOf, type Frame } from './frames.ts';
import type { List } from './table.ts';
import * as pipelines from './pipelines.ts';
import { checkDispatch } from './dispatchLimit.ts';
import type { Checked, Inject } from './inject.ts';

export type IndirectDraw =
  | { readonly vertexCount: number; readonly firstVertex?: number }
  | { readonly indexCount: number; readonly firstIndex?: number; readonly baseVertex?: number };

/** Takes `span` only beside `alive`, as a table's `live()` gives them, or `list` to filter an existing list. */
export type ScanOptions = Omit<ListOptions, 'capacity'> & {
  /** Scans the source slots. Default `'scan'`. */
  readonly mode?: 'scan';
  readonly capacities?: never;
  /**
   * Maps a live slot to its group, such as with a table field's getter. Skips rows whose group is
   * out of range. Default every live row belongs to group 0.
   * @gpu
   */
  readonly group?: (i: number) => number;
} & (
    | {
        /**
         * Sets the number of slots, including dead slots. Indices range from `0` to `capacity - 1`.
         * Default the `list`'s capacity when `list` is given.
         */
        readonly capacity: number;
        readonly list?: never;
        /**
         * Tests whether slot `i` holds a live row. A table supplies this through `live()`. Default
         * every slot is live.
         * @gpu
         */
        readonly alive: (i: number) => boolean;
        /**
         * Returns the highest live slot plus one, read when `compact` records, such as a table's
         * from `live()`. Skips the slots above it, so `alive` must be false there. Needs `alive`.
         * Default `capacity`.
         * @cpu
         */
        readonly span?: number | (() => number);
      }
    | {
        /**
         * Sets the number of slots, including dead slots. Indices range from `0` to `capacity - 1`.
         * Default the `list`'s capacity when `list` is given.
         */
        readonly capacity: number;
        readonly list?: never;
        readonly alive?: never;
        readonly span?: never;
      }
    | {
        /**
         * Filters an existing list's live slots, taking its capacity, count and slot indices.
         * Default none, which scans `0` to `capacity - 1`.
         */
        readonly list: List;
        readonly capacity?: never;
        /** Tests whether a listed slot stays in the new list. Default every listed slot. */
        readonly alive?: (i: number) => boolean;
        readonly span?: never;
      }
  );

export interface AppendOptions extends ListOptions {
  /** Enables bounded appends from any invocation. */
  readonly mode: 'append';
  /** Reserves entries per group. Default `capacity` for each group. */
  readonly capacities?: readonly number[];
  readonly list?: never;
  readonly alive?: never;
  readonly group?: never;
  readonly span?: never;
}

export type Options = ScanOptions | AppendOptions;

interface ListOptions {
  /** Sets the number of slots, including dead slots. Indices range from `0` to `capacity - 1`. */
  readonly capacity: number;
  /**
   * Provides one draw per group. Requires 1 to 256 draws. Default an empty draw for each of
   * `groups`, for lists that only dispatch.
   */
  readonly draws?: readonly IndirectDraw[];
  /**
   * Sets the number of groups, from 1 to 256. With `draws`, it must equal their number. Default
   * the number of `draws`, then the number of `capacities`, or 1.
   */
  readonly groups?: number;
  /**
   * Uses `firstInstance` to start each draw at its group's region. Shaders can then find rows with
   * `live.instanceSlot(instanceIndex)`, and one pipeline can draw every group. Throws without the
   * device feature `indirect-first-instance`, because those draws otherwise draw nothing without
   * reporting an error. Default false.
   */
  readonly firstInstance?: boolean;
  /**
   * Sets the threads per workgroup for kernels run by `dispatch`. Each dispatch includes enough
   * workgroups for its live rows. Must be a valid device workgroup width. Default 64.
   */
  readonly workgroupSize?: number;
  /** Names the buffers and pipelines in captures and the GPU debug panel. Default `live`. */
  readonly label?: string;
}

/** Dispatches indirectly through a compute pass with a pipeline set on it. */
export interface IndirectDispatcher {
  dispatchWorkgroupsIndirect(
    buffer: GPUBuffer | (TgpuBuffer<d.AnyWgslData> & IndirectFlag),
    offset: number,
  ): void;
}

/** Draws indirectly through a pass or bundle with a pipeline set on it. */
export interface IndirectDrawer {
  drawIndirect(
    buffer: GPUBuffer | (TgpuBuffer<d.AnyWgslData> & IndirectFlag),
    offset: number,
  ): void;
  drawIndexedIndirect(
    buffer: GPUBuffer | (TgpuBuffer<d.AnyWgslData> & IndirectFlag),
    offset: number,
  ): void;
}

/** Draws a list with its producer's argument layout and hardware instance base. */
export interface Draws extends List {
  readonly instanceSlot: (i: number) => number;
  draw(pass: IndirectDrawer): void;
}

/** Dispatches enough workgroups to visit the published entries. */
export interface Dispatches extends List {
  readonly workgroupSize: number;
  dispatch(pass: IndirectDispatcher): void;
}

export interface Scan extends Lists {
  /**
   * Lists row `i` in `group` from a kernel that already visits the rows, in place of `compact`.
   * Every invocation of the workgroup must call it once, outside any branch, with a group of
   * `groups` or above for a row it doesn't list, because it synchronises the workgroup. Record
   * `finish` after the kernel.
   */
  readonly list: (group: number, i: number) => void;
  /** Rewrites the live slots and instance counts. Record it after the table's flush. */
  compact(pass: TgpuComputePass): void;
}

export interface Append extends Lists {
  /** Appends a valid source slot. Keep attempts per group below 2^32 between finishes. */
  readonly append: (group: number, slot: number) => void;
  /** Returns how many entries the last finish dropped from this group. */
  readonly overflow: (group: number) => number;
  /** Discards pending appends before opening a pass. */
  clear(target: Frame | TgpuCommandEncoder): void;
  /** Discards pending appends inside an open pass. */
  reset(pass: TgpuComputePass): void;
}

export interface Lists extends Disposable {
  /** Returns the same command list on each call for this group. */
  group(g: number): Dispatches;

  /** Reports the source capacity. */
  readonly capacity: number;
  /** Reports the number of groups, one per draw. */
  readonly groups: number;
  /** Reports whether each group's draw starts at its own region, as `firstInstance` asked. */
  readonly firstInstance: boolean;
  /** Fills `slot`, `instanceSlot` and `count` with these lists' buffers, as their defaults do. */
  inject(): Inject;
  /** Returns the slot of live row `i` in `group`. Pass `group` as a captured constant. */
  readonly slot: (group: number, i: number) => number;
  /**
   * Returns the slot drawn by `instanceIndex`. Requires `firstInstance: true`. A shader that calls
   * it without that option fails to resolve.
   */
  readonly instanceSlot: (instanceIndex: number) => number;
  /** Stores the groups consecutively in their reserved regions. */
  readonly slots: TgpuBuffer<d.WgslArray<d.U32>> & StorageFlag;
  /**
   * Returns the live row count for `group` in a shader. Kernels run by
   * `dispatch` must return for threads at or beyond this count. Pass `group` as a captured
   * constant.
   */
  readonly count: (group: number) => number;
  /** Reports the threads per workgroup for kernels run by `dispatch`. */
  readonly workgroupSize: number;
  /** Stores one indirect draw record of 5 words per group, followed in append mode by one overflow word per group. */
  readonly args: TgpuBuffer<d.WgslArray<d.U32>> & IndirectFlag & StorageFlag;
  /**
   * Stores one indirect dispatch record of 3 words per group. Each workgroup has `workgroupSize`
   * threads.
   */
  readonly dispatches: TgpuBuffer<d.WgslArray<d.U32>> & IndirectFlag & StorageFlag;
  /** Updates a group's draw while keeping its instance count. */
  setDraw(group: number, draw: IndirectDraw): void;
  /** Compiles the scan or reset pipeline and the finish pipeline. */
  initAsync(compile?: pipelines.Compile): Promise<void>;
  /**
   * Publishes counts for draws and dispatches and resets the counters for the next publication.
   * Record it after the kernels that call `list` or `append`.
   */
  finish(pass: TgpuComputePass): void;
  /**
   * Draws `group` into the pass with the pipeline set on it. Uses an indexed draw when the group's
   * draw is indexed.
   */
  draw(pass: IndirectDrawer, group: number): void;
  /**
   * Dispatches the pipeline set on the compute pass over the live rows of `group`. Record it after
   * `compact`. Dispatches enough workgroups of `workgroupSize` for `count(group)` threads. Each
   * thread finds its row with `slot(group, i)`.
   */
  dispatch(pass: IndirectDispatcher, group: number): void;
  /** Destroys the buffers. */
  destroy(): void;
}

const ARGS_WORDS = 5; // a drawIndexedIndirect record; a drawIndirect record reads the first 4
const WORKGROUP = 256;
/** Each group takes two words of the listing kernel's workgroup memory. */
const MAX_GROUPS = 256;

type Result<O extends Options> = (O extends { draws: readonly IndirectDraw[] }
  ? { group(g: number): Dispatches & Draws }
  : unknown) &
  (O extends AppendOptions ? Append : Scan);

/**
 * Creates lists over source slots. Each group reserves its own region in the slot buffer.
 *
 * @returns lists you finish after producing entries and destroy after use
 */
export function create<const O extends Options>(
  root: TgpuRoot,
  options: Checked<O, Options> & Options,
): Result<O>;
export function create(root: TgpuRoot, options: Options): Scan | Append {
  const sourceList = options.mode === 'append' ? undefined : options.list;
  const {
    alive,
    group: groupOf,
    firstInstance = false,
    workgroupSize = 64,
    label = 'live',
  } = options;
  const capacity = sourceList ? sourceList.capacity : (options.capacity as number);
  const bounded = options.mode === 'append';
  const groups = options.groups ?? options.draws?.length ?? options.capacities?.length ?? 1;
  if (!Number.isInteger(capacity) || capacity < 1 || capacity > 0xffffffff) {
    throw new RangeError('lists.create: give a positive u32 source capacity.');
  }
  if (!Number.isInteger(groups) || groups < 1 || groups > MAX_GROUPS) {
    throw new RangeError(`lists.create: give 1 to ${MAX_GROUPS} groups, got ${groups}.`);
  }
  if (options.draws && options.draws.length !== groups) {
    throw new RangeError(
      `lists.create: got ${groups} groups but ${options.draws.length} draws; give one draw per group.`,
    );
  }
  const draws = options.draws ?? Array.from({ length: groups }, () => ({ vertexCount: 0 }));
  const sizes = options.capacities ? [...options.capacities] : Array<number>(groups).fill(capacity);
  if (
    sizes.length !== groups ||
    sizes.some((n) => !Number.isInteger(n) || n < 1 || n > 0xffffffff)
  ) {
    throw new RangeError('lists.create: give one positive u32 capacity per group.');
  }
  let total = 0;
  const offsets = sizes.map((n) => {
    const base = total;
    total += n;
    return base;
  });
  const slotBytes = total * 4;
  const limit = root.device.limits.maxStorageBufferBindingSize;
  if (slotBytes > limit || slotBytes > root.device.limits.maxBufferSize || total > 0xffffffff) {
    throw new RangeError(
      `lists.create: the slots need ${slotBytes} bytes to hold ${total} entries in ${groups} groups. ` +
        `The device limit \`maxStorageBufferBindingSize\` is ${limit} bytes. ` +
        'Use fewer groups, a smaller table, or request a higher limit.',
    );
  }
  if (
    !Number.isInteger(workgroupSize) ||
    workgroupSize < 1 ||
    workgroupSize >
      Math.min(
        root.device.limits.maxComputeWorkgroupSizeX,
        root.device.limits.maxComputeInvocationsPerWorkgroup,
      )
  ) {
    throw new RangeError(
      `lists.create: expected workgroupSize to be a valid device workgroup width, got ${workgroupSize}.`,
    );
  }
  // `compact` covers the capacity; `dispatch` covers only the rows a group lists
  if (bounded)
    checkDispatch(root, 'lists.create', 'group capacity', Math.max(...sizes), workgroupSize);
  else checkDispatch(root, 'lists.create', 'capacity', capacity, WORKGROUP);
  if (firstInstance && !root.device.features.has('indirect-first-instance')) {
    throw new Error(
      "lists.create: lists with firstInstance need the device feature 'indirect-first-instance'. " +
        'Request it in requiredFeatures, or capture each group with live.slot(group, i).',
    );
  }

  // Scan lists may only draw, so check the consumer width on their first dispatch.
  let checkedDispatch = bounded;
  const bases = bounded ? tgpu.const(d.arrayOf(d.u32, groups), offsets) : undefined;
  const limits = bounded ? tgpu.const(d.arrayOf(d.u32, groups), sizes) : undefined;
  const drawWords = groups * ARGS_WORDS;
  const slotsBuffer = root
    .createBuffer(d.arrayOf(d.u32, total))
    .$usage('storage')
    .$name(`${label}_slots`);
  const countsBuffer = root
    .createBuffer(d.arrayOf(d.atomic(d.u32), groups))
    .$usage('storage')
    .$name(`${label}_counts`);
  const argsBuffer = root
    .createBuffer(d.arrayOf(d.u32, drawWords + (bounded ? groups : 0)))
    .$usage('storage', 'indirect')
    .$name(`${label}_draws`);
  const dispatchBuffer = root
    .createBuffer(d.arrayOf(d.u32, groups * 3))
    .$usage('storage', 'indirect')
    .$name(`${label}_dispatches`);
  const destroy = () => {
    for (const buffer of [slotsBuffer, countsBuffer, argsBuffer, dispatchBuffer]) buffer.destroy();
  };

  const written = slotsBuffer.as('mutable');
  const counts = countsBuffer.as('mutable');
  const args = argsBuffer.as('mutable');
  const dispatching = dispatchBuffer.as('mutable');
  const read = slotsBuffer.as('readonly');

  // Accessors per instance, filled with its own buffers, so one shader can read several lists
  const drawn = argsBuffer.as('readonly');
  const slots = tgpu.accessor(d.arrayOf(d.u32), read);
  const records = tgpu.accessor(d.arrayOf(d.u32), drawn);
  const inject: Inject = (cfg) => cfg.with(slots, read).with(records, drawn);

  const count = (group: number) => {
    'use gpu';
    return records.$[d.u32(group) * ARGS_WORDS + 1];
  };

  const slot = (group: number, i: number) => {
    'use gpu';
    if (bases !== undefined) return slots.$[bases.$[group] + i];
    return slots.$[d.u32(group) * capacity + i];
  };

  // Without `firstInstance`, every draw starts at instance 0. The instance index cannot identify
  // the group, so reject this accessor instead of reading group 0
  const refuse = tgpu.comptime((): number => {
    throw new Error(
      'lists.create: `instanceSlot` needs live lists created with `firstInstance: true`; read `slot(group, instanceIndex)` instead.',
    );
  });
  const instanceSlot = (instanceIndex: number) => {
    'use gpu';
    if (!firstInstance) return refuse();
    return slots.$[instanceIndex];
  };

  const finishing = tgpu.computeFn({
    workgroupSize: [64],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const g = gid.x;
    if (g >= groups) return;

    const attempts = std.atomicExchange(counts.$[g], 0);
    const n = limits === undefined ? attempts : std.min(attempts, limits.$[g]);
    if (limits !== undefined) {
      args.$[drawWords + g] = attempts - n;
    }
    args.$[g * ARGS_WORDS + 1] = n;
    dispatching.$[g * 3] = std.intdiv(n + (workgroupSize - 1), workgroupSize);
    dispatching.$[g * 3 + 1] = 1;
    dispatching.$[g * 3 + 2] = 1;
  });

  const finishPipeline = root
    .createComputePipeline({ compute: finishing })
    .$name(`${label}_finish`);

  const indexed: boolean[] = [];
  const record = new Uint32Array(ARGS_WORDS);
  const queue = root.device.queue;
  const argsGpu = root.unwrap(argsBuffer);

  let published = false;
  const counted = () => {
    if (published) return;
    throw new Error(
      `lists.create: lists '${label}' have no recorded list yet. Record \`compact(pass)\` after flushing the table, or \`finish(pass)\` after the kernels that build the lists. Do this before drawing or dispatching with the lists.`,
    );
  };

  const finish = (pass: TgpuComputePass) => {
    published = true;
    pass.setPipeline(finishPipeline);
    pass.dispatchWorkgroups(Math.ceil(groups / 64));
  };

  const checkGroup = (g: number) => {
    if (!Number.isInteger(g) || g < 0 || g >= groups) {
      throw new RangeError(`lists.create: invalid list group ${g}.`);
    }
  };

  const setDraw = (group: number, draw: IndirectDraw) => {
    checkGroup(group);
    record.fill(0);
    const first = firstInstance ? offsets[group] : 0;
    const hasIndices = 'indexCount' in draw;
    if (hasIndices) {
      record[0] = draw.indexCount;
      record[2] = draw.firstIndex ?? 0;
      record[3] = draw.baseVertex ?? 0;
      record[4] = first;
    } else {
      record[0] = draw.vertexCount;
      record[2] = draw.firstVertex ?? 0;
      record[3] = first;
    }
    indexed[group] = hasIndices;

    const offset = group * ARGS_WORDS * 4;
    queue.writeBuffer(argsGpu, offset, record.buffer, 0, 4);
    queue.writeBuffer(argsGpu, offset + 8, record.buffer, 8, 12);
  };

  draws.forEach((draw, group) => setDraw(group, draw));

  const views = offsets.map((base, g) => {
    const local = (i: number) => {
      'use gpu';
      return slots.$[d.u32(base) + i];
    };
    const view: Dispatches = {
      capacity: sizes[g],
      workgroupSize,
      count: () => {
        'use gpu';
        return records.$[g * ARGS_WORDS + 1];
      },
      slot: local,
      dispatch: (pass) => common.dispatch(pass, g),
    };
    if (!options.draws) return view;
    return {
      ...view,
      instanceSlot: firstInstance ? instanceSlot : local,
      draw: (pass: IndirectDrawer) => common.draw(pass, g),
    } satisfies Dispatches & Draws;
  });

  const common: Lists = {
    group(g) {
      checkGroup(g);
      return views[g];
    },
    initAsync: (compile = pipelines.compile) => compile([producer, finishPipeline]),
    capacity,
    groups,
    firstInstance,

    inject: () => inject,

    slot,
    instanceSlot,
    count,
    workgroupSize,
    slots: slotsBuffer,
    args: argsBuffer,
    dispatches: dispatchBuffer,
    setDraw,

    finish,

    draw(pass, group) {
      // A render bundle records its draws once, before the first frame lists anything
      if (!('finish' in pass)) counted();
      const offset = group * ARGS_WORDS * 4;
      if (indexed[group]) pass.drawIndexedIndirect(argsBuffer, offset);
      else pass.drawIndirect(argsBuffer, offset);
    },

    dispatch(pass, group) {
      if (!checkedDispatch) {
        checkDispatch(root, 'lists.create', 'capacity', capacity, workgroupSize);
        checkedDispatch = true;
      }
      counted();
      pass.dispatchWorkgroupsIndirect(dispatchBuffer, group * 12);
    },

    destroy,
    [Symbol.dispose]: destroy,
  };

  let producer: typeof finishPipeline;
  if (bases && limits) {
    const append = tgpu
      .fn([d.u32, d.u32])((group, i) => {
        'use gpu';
        if (group >= groups || i >= capacity) return;
        const at = std.atomicAdd(counts.$[group], 1);
        if (at < limits.$[group]) written.$[bases.$[group] + at] = i;
      })
      .$name(`${label}_append`);
    const reset = tgpu.computeFn({
      workgroupSize: [64],
      in: { gid: d.builtin.globalInvocationId },
    })(({ gid }) => {
      'use gpu';
      if (gid.x < groups) std.atomicStore(counts.$[gid.x], 0);
    });
    producer = root.createComputePipeline({ compute: reset }).$name(`${label}_reset`);
    return {
      ...common,
      append,
      overflow: (g) => {
        'use gpu';
        return records.$[drawWords + d.u32(g)];
      },
      clear(target) {
        root.unwrap(encoderOf(target)).clearBuffer(root.unwrap(countsBuffer));
      },
      reset(pass) {
        pass.setPipeline(producer);
        pass.dispatchWorkgroups(Math.ceil(groups / 64));
      },
    };
  }

  // Workgroup memory starts at zero, and the first row listed in a group reserves the whole
  // workgroup's range with one global atomic
  const localCounts = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), groups));
  const localBase = tgpu.workgroupVar(d.arrayOf(d.u32, groups));
  const list = tgpu
    .fn([d.u32, d.u32])((group, i) => {
      'use gpu';
      const listed = group < groups;
      let local = d.u32(0);
      if (listed) local = std.atomicAdd(localCounts.$[group], 1);
      std.workgroupBarrier();
      if (listed && local === 0) {
        localBase.$[group] = std.atomicAdd(counts.$[group], std.atomicLoad(localCounts.$[group]));
      }
      std.workgroupBarrier();
      if (listed) written.$[group * capacity + localBase.$[group] + local] = i;
    })
    .$name(`${label}_list`);

  const compact = tgpu.computeFn({
    workgroupSize: [WORKGROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    const i = gid.x;
    let group = d.u32(groups);
    if (sourceList !== undefined) {
      let slotIndex = d.u32(0);
      if (i < sourceList.count()) {
        slotIndex = sourceList.slot(i);
        if (alive === undefined || alive(slotIndex)) {
          group = groupOf === undefined ? d.u32(0) : d.u32(groupOf(slotIndex));
        }
      }
      list(group, slotIndex);
      return;
    }
    if (i < capacity) {
      if (alive === undefined || alive(i)) {
        group = groupOf === undefined ? d.u32(0) : d.u32(groupOf(i));
      }
    }
    list(group, i);
  });

  producer = root.createComputePipeline({ compute: compact }).$name(`${label}_compact`);
  return {
    ...common,
    list,
    compact(pass) {
      const span = options.span;
      const rows = typeof span === 'function' ? span() : (span ?? capacity);
      if (rows > 0) {
        pass.setPipeline(producer);
        pass.dispatchWorkgroups(Math.ceil(rows / WORKGROUP));
      }
      finish(pass);
    },
  };
}
