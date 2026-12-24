/**
 * Sorts keys and an optional payload together in a compute pass.
 *
 * @module
 * @owns buffers, pipelines, bind groups: counts per 2 048 keys, a copy of the keys and payload to
 * sort through, and the scan of the counts. With `when`, one more pipeline and its dispatch sizes
 * @records `sort` in a compute pass after whatever writes the keys
 */

import {
  d,
  std,
  tgpu,
  type StorageFlag,
  type TgpuBuffer,
  type TgpuComputePass,
  type TgpuRoot,
} from 'typegpu';
import * as pipelines from './pipelines.ts';
import { createRadixSorter } from './sort/index.ts';

/** This type is the schema of a key: `u32`, `i32` or `f32`. */
export type Key = d.U32 | d.I32 | d.F32;

type Storage<T extends d.AnyWgslData> = TgpuBuffer<d.WgslArray<T>> & StorageFlag;

export interface Options<K extends Key = Key, V extends d.AnyWgslData = d.AnyWgslData> {
  /**
   * Holds a payload, such as indices into your own data, that moves with its key. It has as many
   * elements as `keys`. With `out`, it requires `out.values`. Default no payload.
   */
  readonly values?: Storage<V>;
  /**
   * Receives the sorted keys and payload, and leaves `keys` and `values` as they were. Default
   * sorting `keys` and `values` in place.
   */
  readonly out?: { readonly keys: Storage<K>; readonly values?: Storage<V> };
  /** Puts the largest key first with `'descending'`. Default `'ascending'`. */
  readonly direction?: 'ascending' | 'descending';
  /**
   * Clamps each key into `[min, max]`. Integer keys sort from `min`, in the bits `max - min`
   * needs; `f32` keys sort in `2^keyBits` even steps, where keys in one step keep their order.
   * Default the whole range of the key's type.
   */
  readonly range?: [min: number, max: number];
  /**
   * Sorts by this many low bits of the key that `range` or `key` makes, eight a pass. Below 32 on
   * `i32` and `f32` keys requires `range` or `key`. Default what `range` needs, or 32.
   */
  readonly keyBits?: number;
  /**
   * Maps a key to a `u32` whose order is the sort order, in place of the map for the key's type.
   * It is a `'use gpu'` function, and `range` cannot be set with it. Default the key's own order.
   * @gpu
   */
  readonly key?: (key: number) => number;
  /**
   * Leaves out the elements with this key, such as culled ones, before `range` or `key` maps it.
   * The others sort to the front, `kept` reads how many they are, and what follows them is
   * undefined. Default none.
   */
  readonly skip?: number;
  /**
   * Reads on the GPU how many elements to sort, from the front, such as the rows a kernel wrote.
   * What follows them is undefined. Default the buffer's length.
   * @gpu
   */
  readonly count?: () => number;
  /**
   * Says on the GPU whether to sort. A sort it turns down costs next to nothing and leaves the last
   * result and `kept` in place, for keys that change in some frames only. Default always.
   * @gpu
   */
  readonly when?: () => boolean;
}

/** This type sorts a key buffer, with its payload, each time it records. */
export interface Sorter {
  /** Records the sort into a compute pass. */
  sort(pass: TgpuComputePass): void;
  /**
   * Reads how many elements the last sort kept: all it sorted, without `skip`.
   * @gpu
   */
  readonly kept: () => number;
  /** Compiles the sort's pipelines. Calling it is optional. */
  initAsync(compile?: pipelines.Compile): Promise<void>;
  /** Destroys the buffers the sort made and keeps `keys` and its payload. */
  destroy(): void;
  [Symbol.dispose](): void;
}

/**
 * Creates a stable radix sort of a buffer of keys, eight bits a pass, which carries a payload
 * along. Keys that compare equal keep their order, so a sort repeats exactly. Its cost follows the
 * buffer's length, or `count`, and `keyBits`, not the keys' order. An `f32` sort ranks -0 and +0 equal.
 *
 * @param keys the buffer to sort, with `storage` usage
 * @returns a sorter you destroy
 */
export function create<K extends Key, V extends d.AnyWgslData = d.AnyWgslData>(
  root: TgpuRoot,
  keys: Storage<K>,
  options: Options<K, V> = {},
): Sorter {
  return wrap(root, createRadixSorter(root, keys, options), options.when);
}

/** The most keys `order` sorts, since it packs an index into 24 bits. */
export const MAX_ORDER = 2 ** 24;

/**
 * Creates a stable sort of `u32` keys by their low 16 bits that leaves the index each came from in
 * its place, such as the order to draw rows in. It takes half the memory of `create` with those
 * indices as `values`, and no kernel has to write them.
 *
 * @param keys the buffer to sort, of at most `MAX_ORDER` keys, with `storage` usage. Write every
 * key again before the next sort
 * @returns a sorter you destroy
 */
export function order(
  root: TgpuRoot,
  keys: Storage<d.U32>,
  options: Pick<Options, 'skip' | 'count' | 'when'> = {},
): Sorter {
  const { when, ...rest } = options;
  const count = keys.dataType.elementCount;
  if (count > MAX_ORDER) {
    throw new RangeError(
      `sorter: \`order\` sorts up to ${MAX_ORDER} keys, not ${count}. Use \`create\` with the indices as \`values\`.`,
    );
  }
  return wrap(root, createRadixSorter(root, keys, { ...rest, keyBits: 16, order: true }), when);
}

type Radix = ReturnType<typeof createRadixSorter>;
type Size = [x: number, y: number, z: number];

/** Records the sort's dispatches with sizes a kernel sets to nothing while `when` is false. */
function gate(root: TgpuRoot, radix: Radix, when: () => boolean) {
  let each: (size: Size) => void;
  let into: Pick<TgpuComputePass, 'setPipeline'> = { setPipeline() {} };
  const pass = {
    resourceType: 'compute-pass',
    setPipeline: (pipeline) => into.setPipeline(pipeline),
    dispatchWorkgroups: (x, y = 1, z = 1) => each([x, y, z]),
  } as TgpuComputePass;

  const found: Size[] = [];
  each = (size) => found.push(size);
  radix.run({ pass });

  const count = found.length;
  const Sizes = d.arrayOf(d.vec3u, count);
  const sizes = tgpu.const(
    Sizes,
    found.map((size) => d.vec3u(...size)),
  );
  const args = root.createBuffer(Sizes).$usage('storage', 'indirect');
  const argsMut = args.as('mutable');
  const pipeline = root
    .createComputePipeline({
      compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
        'use gpu';
        const runs = when();
        for (let i = 0; i < count; i++) {
          argsMut.$[i] = std.select(d.vec3u(), sizes.$[i]!, runs);
        }
      }),
    })
    .$name('sorter-when');

  return {
    pipeline,
    sort(target: TgpuComputePass) {
      target.setPipeline(pipeline);
      target.dispatchWorkgroups(1);
      let step = 0;
      into = target;
      each = () => target.dispatchWorkgroupsIndirect(args, 16 * step++);
      radix.run({ pass });
    },
    destroy: () => args.destroy(),
  };
}

function wrap(root: TgpuRoot, radix: Radix, when?: () => boolean): Sorter {
  const gated = when && gate(root, radix, when);
  const destroy = () => {
    radix.destroy();
    gated?.destroy();
  };
  return {
    sort: gated?.sort ?? ((pass) => radix.run({ pass })),
    kept: radix.kept,
    initAsync: (compile = pipelines.compile) =>
      compile([...radix.pipelines, ...(gated ? [gated.pipeline] : [])]),
    destroy,
    [Symbol.dispose]: destroy,
  };
}
