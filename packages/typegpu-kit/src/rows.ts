/**
 * Visits live rows on the GPU. `Live` describes any rows: a table's, a list's, a grid's sorted
 * items, a particle system's or the first so many of a buffer. `each` builds the kernel that runs
 * a function once per live row.
 *
 * @module
 * @binds 1 storage, 1 uniform: a kernel over a table's rows, its live bits and span
 * @binds 2 storage: a kernel over a list's rows, its slots and their count
 * @owns 1 pipeline: `each`'s kernel
 * @records `dispatch` in a compute pass you opened, once per step or frame
 */

import { d, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import * as pipelines from './pipelines.ts';

/** Sets the threads per workgroup of every kernel that visits rows. */
export const WORKGROUP = 64;

/**
 * Describes live rows for code that visits them. `{ capacity }` alone names every slot below it. A
 * table's `live()` adds which slots hold a row, and a list names its slots itself.
 */
export interface Live {
  /** Limits the number of rows. */
  readonly capacity: number;
  /**
   * Tests whether a slot holds a live row. False at and beyond the span. Default every slot does.
   * @gpu
   */
  readonly alive?: (slot: number) => boolean;
  /**
   * Returns the highest live slot plus one as a kernel records its dispatch. A table's uploads its
   * changes first. Default the capacity.
   * @cpu
   */
  readonly span?: () => number;
  /**
   * Returns how many rows a list holds, at entries `0` to `count() - 1`. Default the capacity.
   * @gpu
   */
  readonly count?: () => number;
  /**
   * Returns the slot of a list's entry. Default the entry itself.
   * @gpu
   */
  readonly slot?: (entry: number) => number;
  /**
   * Dispatches the pipeline set on the pass over the rows, `WORKGROUP` threads a workgroup. Default
   * enough for the span.
   * @cpu
   */
  readonly dispatch?: (pass: TgpuComputePass) => void;
}

/** Finds rows by testing every slot, as a table's `live()` does. A `List` names its slots instead. */
export interface Slots extends Live {
  readonly slot?: never;
}

/** Names slots in dense order, as lists and a grid's `sorted` do. */
export interface List extends Live {
  readonly count: () => number;
  readonly slot: (entry: number) => number;
}

/** Runs a function once per live row. */
export interface Each {
  /** Runs the function over the rows, in a compute pass you opened. */
  dispatch(pass: TgpuComputePass): void;
  /** Compiles the kernel. Calling it is optional. */
  initAsync(compile?: pipelines.Compile): Promise<void>;
}

export interface EachOptions {
  /** Names the pipeline in captures and the GPU debug panel. Default `each`. */
  readonly label?: string;
}

/**
 * Dispatches a pipeline of your own over live rows, `WORKGROUP` threads a workgroup.
 *
 * @param live the rows, as `each` takes them
 * @param pass a compute pass with the pipeline set
 * @returns nothing; an empty table dispatches nothing
 */
export function dispatch(live: Live, pass: TgpuComputePass) {
  if (live.dispatch) return live.dispatch(pass);
  const threads = live.span ? live.span() : live.capacity;
  if (threads > 0) pass.dispatchWorkgroups(Math.ceil(threads / WORKGROUP));
}

/**
 * Builds a kernel that calls `body` with the slot of every live row.
 *
 * @param root the root, or `root.pipe(fill)` for what `body` reads
 * @param live the rows, such as `enemies.live()`, `list.groups[0]` or `{ capacity: 1024 }`
 * @param body a `'use gpu'` function of a row's slot
 * @returns a kernel you dispatch
 */
export function each(
  root: Pick<TgpuRoot, 'createComputePipeline'>,
  live: Live,
  body: (slot: number) => void,
  options: EachOptions = {},
): Each {
  const { capacity, alive, count, slot } = live;
  const visit = tgpu.computeFn({
    workgroupSize: [WORKGROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (count !== undefined) {
      if (gid.x >= count()) return;
    } else if (gid.x >= capacity) return;
    let i = gid.x;
    if (slot !== undefined) i = d.u32(slot(gid.x));
    if (alive !== undefined && !alive(i)) return;
    body(i);
  });
  const pipeline = root
    .createComputePipeline({ compute: visit })
    .$name(options.label ?? (body.name || 'each'));

  return {
    dispatch(pass) {
      pass.setPipeline(pipeline);
      dispatch(live, pass);
    },
    initAsync: (compile = pipelines.compile) => compile([pipeline]),
  };
}
