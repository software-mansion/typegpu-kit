/**
 * Lists live rows by group on the GPU, with one indirect draw and one indirect dispatch per group.
 *
 * @module
 * @binds 1 storage: `slot`, the listed slots
 * @binds 1 storage: `count`, the indirect records
 * @binds 2 storage: `append`, the slots and their counts
 * @binds 2 storage: `finish`, the counts and the indirect records
 * @owns 3 or 4 buffers, 2 or 3 pipelines: the slots each group holds, their counts, the indirect
 * records and, with one group, a bit per source row; the kernels that gather and publish
 * @records `compact` in a compute pass, or `finish` after kernels of yours that `append`, then
 * `draw` or `dispatch` each group.
 */

import {
  d,
  std,
  tgpu,
  type IndirectFlag,
  type StorageFlag,
  type TgpuBuffer,
  type TgpuComputePass,
  type TgpuMutable,
  type TgpuRoot,
} from 'typegpu';
import * as pipelines from './pipelines.ts';
import * as rows from './rows.ts';
import { checkDispatch, checkStorage, type Checked } from './inject.ts';

/** Draws vertices without an index buffer, such as `quads.STRIP`. */
export interface VertexDraw {
  readonly vertexCount: number;
  readonly firstVertex?: number;
}

/** Draws a range of an index buffer, such as a mesh's or `trails.drawOf(length)`. */
export interface IndexedDraw {
  readonly indexCount: number;
  readonly firstIndex?: number;
  readonly baseVertex?: number;
}

export type IndirectDraw = VertexDraw | IndexedDraw;

export interface Options {
  /**
   * Maps a live row's slot to its group, such as with a table field's getter. `compact` skips rows
   * whose group is `groups` or above, such as `lists.NONE`. Default group 0.
   * @gpu
   */
  readonly group?: (slot: number) => number;
  /** Provides one draw per group. Default none, for lists that only dispatch. */
  readonly draws?: readonly IndirectDraw[];
  /** Sets the number of groups. With `draws`, their number. Default 1. */
  readonly groups?: number;
  /**
   * Sets the threads that a group's `dispatch` runs for each row it lists. 64 gives every row a
   * workgroup, for a kernel that spreads one row's work over its threads. Default 1.
   */
  readonly threads?: number;
  /** Names the buffers and pipelines in captures and the GPU debug panel. Default `live`. */
  readonly label?: string;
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

/** Holds one group's rows, for `rows.each`, a grid, another list or a dispatch of your own. */
export interface Group extends rows.List {
  readonly dispatch: (pass: TgpuComputePass) => void;
}

/**
 * Holds one group's rows with its indirect draw. `slot(instanceIndex)` finds the row it draws. Its
 * type carries the draw, so a drawing that needs an index buffer refuses a list without one.
 */
export interface Draws<D extends IndirectDraw = IndirectDraw> extends Group {
  /** Holds the draw of each row, from the `draws` option. */
  readonly command: D;
  /** Draws the group into the pass with the pipeline set on it. */
  draw(pass: IndirectDrawer): void;
}

/** Gives a list with draws one group for each, typed by it. */
type Drawn<A extends readonly IndirectDraw[]> = { readonly [I in keyof A]: Draws<A[I]> };

export interface Lists<G extends readonly Group[] = readonly Group[]> extends Disposable {
  /** Gives each group's rows. */
  readonly groups: G;
  /** Reports how many rows each group can hold, the source's capacity. */
  readonly capacity: number;
  /** Returns the slot of entry `i` of a group, which can vary, as `groups[g].slot` does for one. */
  readonly slot: (group: number, i: number) => number;
  /** Stores the groups' slots, `capacity` words each. */
  readonly slots: TgpuBuffer<d.WgslArray<d.U32>> & StorageFlag;
  /**
   * Stores one indirect draw record of 5 words per group, then one indirect dispatch record of 3
   * words per group. Word 1 of a draw is its group's count.
   */
  readonly args: TgpuBuffer<d.WgslArray<d.U32>> & IndirectFlag & StorageFlag;
  /**
   * Adds a slot to a group, from any branch of a compute shader, and returns its entry there, as
   * `groups[g].slot(entry)` finds it once finished. Returns `NONE` for a full group, or one of
   * `groups` or above. Record `finish` after the kernels that append, in place of `compact`. Slots
   * land in any order.
   */
  readonly append: (group: number, slot: number) => number;
  /** Publishes what kernels appended since the last `finish`. */
  finish(pass: TgpuComputePass): void;
  /** Lists the source's live rows. */
  compact(pass: TgpuComputePass): void;
  /** Compiles the pipelines. Calling it is optional. */
  initAsync(compile?: pipelines.Compile): Promise<void>;
  /** Destroys the buffers. */
  destroy(): void;
}

/** A group no lists have, so `compact` and `append` skip the row, and the entry of a skipped one. */
export const NONE = 0xffffffff;

const BLOCK = 256; // threads that list one group in its source's order
const WORDS = BLOCK / 32;
const DRAW = 5; // words of a drawIndexedIndirect record; a drawIndirect record reads the first 4
const DISPATCH = 3;

/**
 * Creates lists of a source's live rows.
 *
 * @param source the rows to list, such as a table's `live()` or `{ capacity }`
 * @returns lists you compact and destroy
 */
export function create<const O extends Options>(
  root: TgpuRoot,
  source: rows.Live,
  // `O['draws']` infers literal draws, which type the groups
  options?: Checked<O, Options> & Options & { readonly draws?: O['draws'] },
): Lists<
  O extends { readonly draws: infer A extends readonly IndirectDraw[] }
    ? Drawn<A>
    : readonly Group[]
>;
export function create(root: TgpuRoot, source: rows.Live, options: Options = {}): Lists {
  const { group: groupOf, draws, threads = 1, label = 'live' } = options;
  const { capacity } = source;
  const groups = options.groups ?? draws?.length ?? 1;
  if (draws && draws.length !== groups) {
    throw new RangeError(`lists.create: got ${groups} groups but ${draws.length} draws.`);
  }
  checkDispatch(root, 'lists.create', 'capacity', capacity * threads, rows.WORKGROUP);
  checkStorage(root, 'lists.create', "the groups' slots", capacity * groups * 4);

  const slotsBuffer = root
    .createBuffer(d.arrayOf(d.u32, capacity * groups))
    .$usage('storage')
    .$name(`${label}_slots`);
  const countsBuffer = root
    .createBuffer(d.arrayOf(d.atomic(d.u32), groups))
    .$usage('storage')
    .$name(`${label}_counts`);
  const dispatches = groups * DRAW;
  const commands: readonly IndirectDraw[] =
    draws ?? Array.from({ length: groups }, () => ({ vertexCount: 0 }));
  const records = [
    ...commands.map((draw) =>
      'indexCount' in draw
        ? [draw.indexCount, 0, draw.firstIndex ?? 0, draw.baseVertex ?? 0, 0]
        : [draw.vertexCount, 0, draw.firstVertex ?? 0, 0, 0],
    ),
    ...commands.map(() => [0, 1, 1]),
  ].flat();
  const argsBuffer = root
    .createBuffer(d.arrayOf(d.u32, records.length), records)
    .$usage('storage', 'indirect')
    .$name(`${label}_args`);

  const written = slotsBuffer.as('mutable');
  const slots = slotsBuffer.as('readonly');
  const counts = countsBuffer.as('mutable');
  const args = argsBuffer.as('mutable');
  const published = argsBuffer.as('readonly');

  const slot = (group: number, i: number) => {
    'use gpu';
    return slots.$[d.u32(group) * capacity + d.u32(i)];
  };

  const append = tgpu
    .fn(
      [d.u32, d.u32],
      d.u32,
    )((group, i) => {
      'use gpu';
      if (group >= groups) return NONE;
      const at = std.atomicAdd(counts.$[group], 1);
      if (at >= capacity) return NONE;
      written.$[group * capacity + at] = i;
      return at;
    })
    .$name(`${label}_append`);

  const ordered =
    groups === 1 && !source.dispatch
      ? inOrder(root, source, groupOf, { slots: written, counts, label })
      : undefined;
  const freed = ordered?.destroy;
  const listing =
    ordered ??
    rows.each(
      root,
      source,
      (i) => {
        'use gpu';
        append(groupOf === undefined ? d.u32(0) : d.u32(groupOf(i)), i);
      },
      { label: `${label}_compact` },
    );

  const finishing = rows.each(
    root,
    { capacity: groups },
    (g) => {
      'use gpu';
      const n = std.min(std.atomicExchange(counts.$[g], 0), capacity);
      args.$[g * DRAW + 1] = n;
      args.$[dispatches + g * DISPATCH] = std.intdiv(
        n * threads + (rows.WORKGROUP - 1),
        d.u32(rows.WORKGROUP),
      );
    },
    { label: `${label}_finish` },
  );

  let finished = false;
  const listed = () => {
    if (finished) return;
    throw new Error(
      `lists.create: '${label}' has listed nothing yet. Record \`compact(pass)\`, or \`finish(pass)\` after the kernels that append, before drawing or dispatching a group.`,
    );
  };

  const all = commands.map((command, g): Draws => {
    const indexed = 'indexCount' in command;
    return {
      command,
      capacity,
      count: () => {
        'use gpu';
        return published.$[g * DRAW + 1];
      },
      slot: (i) => {
        'use gpu';
        return slot(g, i);
      },
      dispatch(pass) {
        listed();
        pass.dispatchWorkgroupsIndirect(argsBuffer, (dispatches + g * DISPATCH) * 4);
      },
      draw(pass) {
        // A render bundle records its draws once, before the first frame lists anything
        if (!('finish' in pass)) listed();
        const offset = g * DRAW * 4;
        if (indexed) pass.drawIndexedIndirect(argsBuffer, offset);
        else pass.drawIndirect(argsBuffer, offset);
      },
    };
  });

  const finish = (pass: TgpuComputePass) => {
    finished = true;
    finishing.dispatch(pass);
  };
  const destroy = () => {
    for (const buffer of [slotsBuffer, countsBuffer, argsBuffer]) buffer.destroy();
    freed?.();
  };

  return {
    groups: all,
    capacity,
    slot,
    slots: slotsBuffer,
    args: argsBuffer,
    append,
    finish,
    compact(pass) {
      listing.dispatch(pass);
      finish(pass);
    },
    initAsync: (compile = pipelines.compile) => compile([listing, finishing]),
    destroy,
    [Symbol.dispose]: destroy,
  };
}

interface Into {
  readonly slots: TgpuMutable<d.WgslArray<d.U32>>;
  readonly counts: TgpuMutable<d.WgslArray<d.Atomic<d.U32>>>;
  readonly label: string;
}

/**
 * Lists one group in its source's order, the same every frame, so see-through rows never swap. The
 * first kernel marks a block's rows with a bit each, the second places each after those before it.
 */
function inOrder(root: TgpuRoot, source: rows.Live, groupOf: Options['group'], into: Into) {
  const { capacity, alive, span, count, slot } = source;
  const { slots, counts, label } = into;
  const slotAt = (entry: number) => {
    'use gpu';
    if (slot !== undefined) return d.u32(slot(entry));
    return d.u32(entry);
  };
  const blocks = Math.ceil(capacity / BLOCK);
  const Scratch = d.struct({
    marks: d.arrayOf(d.u32, blocks * WORDS),
    sums: d.arrayOf(d.u32, blocks),
  });
  const scratchBuffer = root.createBuffer(Scratch).$usage('storage').$name(`${label}_marks`);
  const scratch = scratchBuffer.as('mutable');
  const marked = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), WORDS));
  const before = tgpu.workgroupVar(d.atomic(d.u32));
  const block = tgpu.computeFn({
    workgroupSize: [BLOCK],
    in: {
      gid: d.builtin.globalInvocationId,
      lid: d.builtin.localInvocationIndex,
      wid: d.builtin.workgroupId,
    },
  });

  const mark = block(({ gid, lid, wid }) => {
    'use gpu';
    let entries = d.u32(capacity);
    if (count !== undefined) entries = d.u32(count());
    if (gid.x < entries) {
      const i = slotAt(gid.x);
      if ((alive === undefined || alive(i)) && (groupOf === undefined || groupOf(i) === 0)) {
        std.atomicOr(marked.$[lid >>> 5], d.u32(1) << (lid & 31));
      }
    }
    std.workgroupBarrier();
    if (lid > 0) return;
    let sum = d.u32(0);
    for (const word of tgpu.unroll(std.range(WORDS))) {
      const bits = std.atomicLoad(marked.$[word]);
      scratch.$.marks[wid.x * WORDS + word] = bits;
      sum += std.countOneBits(bits);
    }
    scratch.$.sums[wid.x] = sum;
    std.atomicAdd(counts.$[0], sum);
  });

  const place = block(({ gid, lid, wid }) => {
    'use gpu';
    let earlier = d.u32(0);
    for (let k = lid; k < wid.x; k += BLOCK) earlier += scratch.$.sums[k];
    std.atomicAdd(before.$, earlier);
    std.workgroupBarrier();

    const own = scratch.$.marks[wid.x * WORDS + (lid >>> 5)];
    const bit = d.u32(1) << (lid & 31);
    if ((own & bit) === 0) return;
    let at = std.atomicLoad(before.$) + std.countOneBits(own & (bit - 1));
    for (let word = d.u32(0); word < lid >>> 5; word++) {
      at += std.countOneBits(scratch.$.marks[wid.x * WORDS + word]);
    }
    slots.$[at] = slotAt(gid.x);
  });

  const kernels = [
    root.createComputePipeline({ compute: mark }).$name(`${label}_mark`),
    root.createComputePipeline({ compute: place }).$name(`${label}_place`),
  ];
  return {
    dispatch(pass: TgpuComputePass) {
      const across = Math.ceil((span ? span() : capacity) / BLOCK);
      if (across === 0) return;
      for (const kernel of kernels) {
        pass.setPipeline(kernel);
        pass.dispatchWorkgroups(across);
      }
    },
    initAsync: (compile = pipelines.compile) => compile(kernels),
    destroy: () => scratchBuffer.destroy(),
  };
}
