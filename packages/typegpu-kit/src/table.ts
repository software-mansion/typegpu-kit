/**
 * Stores per-object rows in GPU buffers with stable ids. The CPU and kernels each write their own
 * fields.
 *
 * @module
 * @injects definition its definition's rows, live bits and span, for code written over any table
 * of the definition; each table's `gpu` members carry its own
 * @binds 1 storage: a field, per part, host or device, such as `Boid.position(i)`; `row(i)` binds
 * both parts
 * @binds 1 storage, 1 uniform: `alive(i)`, the live bits and the span; `span()` binds only the
 * uniform
 * @owns 3 or 4 buffers: the host and device rows, the live bits and the span; a part without fields
 * has no buffer. With `history`, a part's buffer holds last frame's rows after its own, and 1 more
 * carries the device rows there
 * @records nothing without `history`: a dispatch over `live()` uploads the frame's changes, and
 * `flush()` does for a table no dispatch visits. With `history`, `flush(frame)` once a frame, before
 * the passes that read the table, records the copies of the device rows.
 */

import { join } from './scope.ts';
import {
  d,
  std,
  tgpu,
  type Configurable,
  type StorageFlag,
  type TgpuAccessor,
  type TgpuBuffer,
  type TgpuCommandEncoder,
  type TgpuGenericFn,
  type TgpuRoot,
  type TgpuSlot,
  type TgpuUniform,
} from 'typegpu';
import { encoderOf, identityOf, onSettle, type Frame, type Outcome } from './frames.ts';
import {
  byteViews,
  componentsOf,
  offsetsOf,
  readScalar,
  scalarOf,
  writerOf,
  writeScalar,
  type ByteViews,
  type Writer,
} from './bytes.ts';
import { temporal } from './history.ts';
import { byStage, unfilled, type Inject } from './inject.ts';
import { named } from './named.ts';
import type { Slots } from './rows.ts';

export type Props = Record<string, d.AnyWgslData>;
export type RowArray<P extends Props> = d.WgslArray<d.WgslStruct<P>>;

declare const rowBrand: unique symbol;
/**
 * Identifies a row with its slot in the low bits and its generation in the remaining bits. The
 * slot uses as many bits as capacity requires. Fits in a `u32` and is never 0. The definition
 * brands the id type, as in `RowId<typeof Enemy>`.
 */
export type RowId<T extends AnyTableDef = AnyTableDef> = number & { readonly [rowBrand]: T };

const MAX_CAPACITY = 2 ** 20;
/** Marks every device field of a row as written. */
const ALL = 0xffffffff;
/** Bytes of clean rows a host upload bridges, about what one more `writeBuffer` call costs. */
const HOST_GAP = 4096;
/** With `history`, a new row starts where it is until a frame that shows it submits. */
const ADDED = 1;
const FLUSHED = 2;

/** Tells a definition's shaders which slots of a table hold rows. */
interface Population {
  readonly alive: (i: number) => boolean;
  readonly span: () => number;
  /** Masks a row id to its slot. */
  readonly mask: number;
}

const slotBitsOf = (capacity: number) => Math.max(1, 32 - Math.clz32(capacity - 1));

declare const schemaOf: unique symbol;
/**
 * Reads a field in a shader. Its type carries the field schema, so a `u32` getter cannot pass for
 * an `f32` getter.
 */
export interface Getter<T> extends TgpuGenericFn<(i: number) => d.InferGPU<T>> {
  readonly [schemaOf]?: T;
  pipe(transform: (cfg: Configurable) => Configurable): Getter<T>;
}

/** Provides one getter per field so shaders load only the fields they use. */
export type Getters<P extends Props> = { readonly [K in keyof P]: Getter<P[K]> };

type Reserved = 'host' | 'device' | 'row' | 'alive' | 'span' | 'slotOf' | '~parts';
type Unreserved = { readonly [K in Reserved]?: 'is reserved by table.define' };
type NotIn<H> = { readonly [K in keyof H]?: 'is a host field already' };

interface Parts<N extends string, H extends Props, D extends Props> {
  /** Labels types and WGSL. It is not a lookup key. */
  readonly name: N;
  readonly host: d.WgslStruct<H> | undefined;
  readonly device: d.WgslStruct<D> | undefined;
  /** Describes the whole row that `row(i)` returns. */
  readonly row: d.WgslStruct<H & D>;
  readonly population: TgpuSlot<Population>;
  /** Offsets slots to last frame's rows: `capacity` in code compiled with `previously`, else 0. */
  readonly back: TgpuAccessor<d.U32>;
  readonly writers: Readonly<Record<string, Writer>>;
  readonly defaults: Readonly<Record<string, unknown>>;
  /** Counts the tables created from the definition, so each starts its generations elsewhere. */
  tables: number;
}

/** Defines a table layout and its shader functions without a root. */
export type TableDef<N extends string, H extends Props, D extends Props> = Getters<H> &
  Getters<D> & {
    /** Provides CPU-written rows with read-only shader access. */
    readonly host: TgpuAccessor<RowArray<H>>;
    /**
     * Provides GPU-written rows with read-write access in compute pipelines and read-only access
     * in render pipelines.
     */
    readonly device: TgpuAccessor<RowArray<D>>;
    /**
     * Returns a copy of the whole row, including every field, for helpers that take a row value.
     */
    readonly row: TgpuGenericFn<(i: number) => d.InferGPU<d.WgslStruct<H & D>>>;
    /** Tests whether slot `i` holds a row. Returns false beyond the span. */
    readonly alive: TgpuGenericFn<(i: number) => boolean>;
    /** Returns the highest live slot plus one. */
    readonly span: TgpuGenericFn<() => number>;
    /**
     * Extracts a slot from a row id, such as an id stored in a host field. Does not check the
     * generation.
     */
    readonly slotOf: TgpuGenericFn<(id: number) => number>;
    readonly '~parts': Parts<N, H, D>;
  };

// oxlint-disable-next-line typescript/no-explicit-any -- matches a definition of any layout
export type AnyTableDef = TableDef<string, any, any>;

type NameOf<T extends AnyTableDef> = T['~parts']['name'];

type HostOf<T extends AnyTableDef> = NonNullable<T['~parts']['host']>['propTypes'];

type DeviceOf<T extends AnyTableDef> = NonNullable<T['~parts']['device']>['propTypes'];

/**
 * Gives a definition's shader members bound to one table: its getters, `row`, `alive`, `span`,
 * `slotOf`, `host` and `device`, which read that table in any pipeline without a fill.
 */
type GpuMembers<T extends AnyTableDef> = Omit<
  TableDef<NameOf<T>, HostOf<T>, DeviceOf<T>>,
  '~parts'
>;

/** Gives the whole row type as read by shaders, for helpers that take a row value. */
export type RowOf<T extends AnyTableDef> = d.InferGPU<d.WgslStruct<HostOf<T> & DeviceOf<T>>>;

/**
 * Creates an array schema for host or device rows, for a buffer or history you manage. Throws if
 * capacity is not an integer in [1, 2^20] or the selected part has no fields.
 *
 * @param def the definition, from `table.define`
 * @param part `'host'` or `'device'`
 * @param capacity how many rows the array holds
 * @returns an array schema of the part's rows
 */
export function rows<T extends AnyTableDef, P extends 'host' | 'device'>(
  def: T,
  part: P,
  capacity: number,
): RowArray<P extends 'host' ? HostOf<T> : DeviceOf<T>> {
  if (!Number.isInteger(capacity) || capacity < 1 || capacity > MAX_CAPACITY) {
    throw new RangeError(`A table's capacity must be an integer in [1, 2^20], got ${capacity}.`);
  }
  const schema = def['~parts'][part];
  if (!schema) throw new Error(`The table '${def['~parts'].name}' has no ${part} part.`);
  return d.arrayOf(schema, capacity);
}

function getter(source: TgpuAccessor<RowArray<Props>>, back: TgpuAccessor<d.U32>, key: string) {
  return (i: number) => {
    'use gpu';
    return std.copy(source.$[d.u32(i) + back.$][key]);
  };
}

const RESERVED = new Set<string>([
  'host',
  'device',
  'row',
  'alive',
  'span',
  'slotOf',
  '~parts',
] satisfies Reserved[]);

/**
 * Declares CPU-written `host` fields and GPU-written `device` fields using the records accepted by
 * `d.struct`. Throws if no fields are declared, a field
 * appears in both parts, the CPU writer cannot write a field type such as `f16`, or a field uses a
 * reserved member name such as `alive`.
 *
 * `name` labels structs, buffers, WGSL functions and errors. It is not a lookup key. The
 * definition itself brands row ids, as `RowId<typeof Enemy>`.
 *
 * @param name a label for ids and WGSL
 * @param parts the `host` fields the CPU writes, the `device` fields the GPU writes, and the
 * `defaults` a row starts with in every table made from it, over zero
 * @returns a definition whose getters shaders read and that `table.create` allocates
 */
export function define<
  const N extends string,
  H extends Props & Unreserved = {},
  D extends Props & Unreserved & NotIn<H> = {},
>(
  name: N,
  parts: { host?: H; device?: D; defaults?: Defaults<NoInfer<H & D>> },
): TableDef<N, H, D> {
  const hostFields: Props = parts.host ?? {};
  const deviceFields: Props = parts.device ?? {};
  const hostKeys = Object.keys(hostFields);
  const deviceKeys = Object.keys(deviceFields);

  if (hostKeys.length + deviceKeys.length === 0) throw new Error('A table needs a field.');
  for (const key of deviceKeys) {
    if (Object.hasOwn(hostFields, key)) {
      throw new Error(`'${key}' is both a host and a device field; each field has one writer.`);
    }
  }

  const writers: Record<string, Writer> = {};
  for (const [key, schema] of Object.entries({ ...hostFields, ...deviceFields })) {
    if (RESERVED.has(key)) throw new Error(`'${key}' is reserved by table.define.`);
    writers[key] = writerOf(schema, key);
  }

  // TypeGPU cannot lay out empty structs, so omit parts with no fields
  const hostStruct = hostKeys.length > 0 ? d.struct(hostFields).$name(`${name}Host`) : undefined;
  const deviceStruct =
    deviceKeys.length > 0 ? d.struct(deviceFields).$name(`${name}Device`) : undefined;

  const empty = (accessor: string) =>
    unfilled(`\`${name}_${accessor}\``, 'rows', `a \`table.create\` of \`${name}\``);

  // Leave missing parts unfilled so shaders reading them fail with `Missing value`
  const host = tgpu
    .accessor(d.arrayOf(hostStruct ?? d.u32), hostStruct ? empty('host') : undefined)
    .$name(`${name}_host`) as unknown as TgpuAccessor<RowArray<H>>;
  const device = tgpu
    .accessor(d.arrayOf(deviceStruct ?? d.u32), deviceStruct ? empty('device') : undefined)
    .$name(`${name}_device`) as unknown as TgpuAccessor<RowArray<D>>;
  const missing = tgpu.comptime(empty('live'));
  const population = tgpu.slot<Population>({
    alive: (_i) => {
      'use gpu';
      return missing();
    },
    span: missing,
    get mask() {
      return missing();
    },
  });
  const back = tgpu.accessor(d.u32, 0).$name(`${name}_back`);

  // Building getters by key loses H and D, so restore the declared types with casts
  const fields: Record<string, unknown> = {};
  for (const key of hostKeys) {
    fields[key] = named(`${name}_${key}`, getter(host as never, back, key));
  }
  for (const key of deviceKeys) {
    fields[key] = named(`${name}_${key}`, getter(device as never, back, key));
  }

  // A table of one part already has its row's struct
  const only = deviceStruct ? (hostStruct ? undefined : device) : host;
  const whole = only
    ? (hostStruct ?? deviceStruct)!
    : d.struct({ ...hostFields, ...deviceFields }).$name(`${name}Row`);
  const onlyRows = only as unknown as TgpuAccessor<RowArray<Props>>;
  const hostRows = host as unknown as TgpuAccessor<RowArray<Props>>;
  const deviceRows = device as unknown as TgpuAccessor<RowArray<Props>>;

  const row = (i: number) => {
    'use gpu';
    const at = d.u32(i) + back.$;
    if (only !== undefined) return std.copy(onlyRows.$[at]);
    const result = whole() as Record<string, unknown>;
    for (const key of tgpu.unroll(hostKeys)) result[key] = std.copy(hostRows.$[at][key]);
    for (const key of tgpu.unroll(deviceKeys)) result[key] = std.copy(deviceRows.$[at][key]);

    return result;
  };

  return {
    ...(fields as Getters<H> & Getters<D>),
    host,
    device,
    row: named(`${name}_row`, row) as unknown as TableDef<N, H, D>['row'],

    alive: named(`${name}_alive`, (i: number) => {
      'use gpu';
      return population.$.alive(i);
    }),

    span: named(`${name}_span`, () => {
      'use gpu';
      return population.$.span();
    }),

    slotOf: named(`${name}_slotOf`, (id: number) => {
      'use gpu';
      return id & population.$.mask;
    }),

    '~parts': {
      name,
      host: hostStruct as d.WgslStruct<H> | undefined,
      device: deviceStruct as d.WgslStruct<D> | undefined,
      row: whole as unknown as d.WgslStruct<H & D>,
      population,
      back,
      writers,
      defaults: parts.defaults ?? {},
      tables: 0,
    },
  };
}

type Scalar = d.F32 | d.U32 | d.I32;
type Vec2 = d.Vec2f | d.Vec2i | d.Vec2u;
type Vec3 = d.Vec3f | d.Vec3i | d.Vec3u;
type Vec4 = d.Vec4f | d.Vec4i | d.Vec4u;

/**
 * Gives the value a field of schema `T` takes. A vector also takes any array of numbers, such as a
 * `Float32Array` from a math library, and reads its first components.
 */
export type FieldInput<T> = T extends Vec2 | Vec3 | Vec4
  ? d.InferInput<T> | ArrayLike<number>
  : d.InferInput<T>;

type Defaults<P extends Props> = { readonly [K in keyof P]?: FieldInput<P[K]> };

type Schemas<T extends AnyTableDef> = HostOf<T> & DeviceOf<T>;

/** Gives the values `add` and `write` take: any fields of either part. */
export type Values<T extends AnyTableDef> = {
  readonly [K in keyof Schemas<T>]?: FieldInput<Schemas<T>[K]>;
};

type Components<T> = T extends Scalar
  ? [value: number]
  : T extends Vec2
    ? [x: number, y: number]
    : T extends Vec3
      ? [x: number, y: number, z: number]
      : T extends Vec4
        ? [x: number, y: number, z: number, w: number]
        : never;

interface FieldWrite<T, D extends AnyTableDef> {
  /**
   * Writes the whole field. A vector takes any array of numbers and reads its first components.
   * Reuse typed inputs to avoid allocating.
   */
  write(id: RowId<D>, value: FieldInput<T>): void;
}

type FieldSet<T, D extends AnyTableDef> = [Components<T>] extends [never]
  ? {}
  : { set(id: RowId<D>, ...components: Components<T>): void };

type FieldGet<T, D extends AnyTableDef> = T extends Scalar
  ? { get(id: RowId<D>): number }
  : [Components<T>] extends [never]
    ? {}
    : {
        /** Copies the field into `out`, a vector or an array of numbers, and returns `out`. */
        get<O extends d.Infer<T> | Float32Array | number[]>(id: RowId<D>, out: O): O;
      };

/** Provides CPU access to a host field. Writes update the CPU copy and reach the GPU at `flush`. */
export type HostField<T, D extends AnyTableDef> = FieldWrite<T, D> &
  FieldSet<T, D> &
  FieldGet<T, D>;

/**
 * Provides CPU writes to a device field. At `flush`, these writes overwrite values written by
 * kernels.
 */
export type DeviceField<T, D extends AnyTableDef> = FieldWrite<T, D> & FieldSet<T, D>;

/**
 * Gives a handle per field, such as `rows.fields.position`: `write` takes a whole value, `set` its
 * components, and `get` reads a host field.
 */
export type Fields<T extends AnyTableDef> = {
  readonly [K in keyof HostOf<T>]: HostField<HostOf<T>[K], T>;
} & { readonly [K in keyof DeviceOf<T>]: DeviceField<DeviceOf<T>[K], T> };

export interface Options<T extends AnyTableDef> {
  /**
   * Sets the table capacity for its lifetime. Must be an integer in [1, 2^20], with slots from `0`
   * to `capacity - 1`. A row id uses enough bits for the slot and the rest for its generation. The
   * generation has 29 bits at 8 rows and 12 bits at 2^20 rows, and it starts over once a slot has
   * been reused that often, about 4,000 times at 2^20 rows. An id held for longer may then name
   * another row.
   */
  readonly capacity: number;
  /**
   * Sets values for fields omitted by `add`, over the definition's own `defaults`. Fields in
   * neither start at zero. Default none.
   */
  readonly defaults?: Values<T>;
  /**
   * Keeps last frame's rows, which code compiled with `history.previously` reads, such as a
   * drawing's motion. `create` then returns a `HistoryTable`, whose `flush` takes the frame or its
   * encoder. A row added this frame starts where it is, and so does a device field the CPU writes.
   * Default false.
   */
  readonly history?: boolean;
  /**
   * With `'manual'`, only `flush` uploads what the CPU writes, such as to hold writes back from the
   * frame being recorded. Default when a dispatch or a draw visits the rows, and at each submit of
   * a loop made from the same scope.
   */
  readonly upload?: 'manual';
}

/** Reads a population without taking ownership of its buffers. */
export interface Rows<T extends AnyTableDef = AnyTableDef> {
  readonly capacity: number;
  /**
   * Provides the definition's shader members bound to this table, such as `reds.gpu.position(i)`
   * and `reds.gpu.device.$[i]`. A shader reads several tables of one definition through their
   * `gpu` members, with nothing piped.
   */
  readonly gpu: GpuMembers<T>;
  /**
   * Fills the definition's own members with this table's buffers, for code written over any table
   * of the definition, such as a kind's hooks.
   */
  inject(): Inject;
  /**
   * Returns the live rows, for `rows.each`, lists, a grid or a picker. Reading a table through them
   * uploads its changes, unless it keeps history.
   */
  live(): Slots;
}

export interface Table<T extends AnyTableDef> extends Rows<T>, Disposable {
  /** Counts live rows. */
  readonly count: number;
  /** Reports the highest live slot plus one. */
  readonly span: number;
  /**
   * Provides one handle per field. Keep a handle outside a loop instead of reading `fields.x`
   * inside it.
   */
  readonly fields: Fields<T>;

  /** Holds the rows; with `history`, a part's buffer holds last frame's rows from slot `capacity`. */
  readonly buffers: {
    readonly capacity: number;
    readonly host: (TgpuBuffer<RowArray<HostOf<T>>> & StorageFlag) | undefined;
    readonly device: (TgpuBuffer<RowArray<DeviceOf<T>>> & StorageFlag) | undefined;
    readonly live: TgpuBuffer<d.WgslArray<d.U32>> & StorageFlag;
    /** Holds the highest live slot plus one. */
    readonly span: TgpuUniform<d.U32>;
  };
  /**
   * Adds a row in the lowest free slot. Uses defaults for omitted fields. Throws when the table is
   * full, or when a value fails to write, which leaves the slot free.
   */
  add(values?: Values<T>): RowId<T>;
  /** Frees the row slot and makes its id stale. */
  remove(id: RowId<T>): void;
  /** Removes every row. */
  clear(): void;
  /** Tests whether `id` names a live row, without throwing for a stale one. */
  has(id: RowId<T>): boolean;
  /** Writes values to several fields. Device field writes overwrite kernel results at `flush`. */
  write(id: RowId<T>, values: Values<T>): void;
  /** Returns the slot for a row id. Throws if the id is stale. */
  slotOf(id: RowId<T>): number;
  /**
   * Returns the id of the row in `slot`, such as a slot read back from the GPU. Throws if the slot
   * is free.
   */
  idAt(slot: number): RowId<T>;
  /**
   * Uploads changes since the last flush with `queue.writeBuffer`, which land before the next
   * submit. A dispatch over `live()` does this too, so call it only for a table that no dispatch
   * visits before the submit. A `HistoryTable` takes the frame or its encoder and throws without
   * one.
   */
  flush(target?: Frame | TgpuCommandEncoder): void;
  /** Destroys the storage buffers. */
  destroy(): void;
}

type BorrowedPart<
  T extends AnyTableDef,
  K extends 'host' | 'device',
  P extends Props,
> = keyof P extends never
  ? { readonly [Key in K]?: undefined }
  : { readonly [Key in K]: NonNullable<Table<T>['buffers'][Key]> };

type ViewBuffers<T extends AnyTableDef> = BorrowedPart<T, 'host', HostOf<T>> &
  BorrowedPart<T, 'device', DeviceOf<T>> & {
    /**
     * Tells which slots hold rows, such as another table's `live()`. Default every slot of the
     * buffers does.
     */
    readonly live?: Slots;
  };

/**
 * Reads buffers you own, made with `rows`, as rows of a definition.
 *
 * @param def the table definition that describes each row
 * @param buffers the host and device storage, and which slots hold rows
 * @returns rows that read the supplied buffers
 */
export function view<T extends AnyTableDef>(def: T, buffers: ViewBuffers<NoInfer<T>>): Rows<T> {
  const held = Math.min(
    ...[buffers.host, buffers.device].map((buffer) => buffer?.dataType.elementCount ?? Infinity),
  );
  const live = buffers.live ?? { capacity: held };
  const { capacity } = live;
  for (const key of ['host', 'device'] as const) {
    if (def['~parts'][key] !== buffers[key]?.dataType.elementType || held < capacity) {
      throw new Error(
        `The ${key} buffer must match the table definition and hold ${capacity} rows.`,
      );
    }
  }
  const whole = () => {
    'use gpu';
    return d.u32(capacity);
  };
  const { count: span = whole } = live;
  const below = (i: number) => {
    'use gpu';
    return i < span();
  };
  const { alive = below } = live;
  return bindRows(def, buffers.host, buffers.device, { alive, span }, () => live, capacity);
}

function bindRows<T extends AnyTableDef>(
  def: T,
  host: Table<T>['buffers']['host'],
  device: Table<T>['buffers']['device'],
  test: Pick<Population, 'alive' | 'span'>,
  live: () => Slots,
  capacity: number,
  history = false,
): Rows<T> {
  const { name, writers, back, population } = def['~parts'];
  const hostRows = host?.as('readonly');
  const deviceRows = device && byStage(device);
  const people: Population = { ...test, mask: 2 ** slotBitsOf(capacity) - 1 };

  const fill: Inject = (cfg) => {
    let filled = cfg.with(population, people);
    if (history) filled = filled.with(back, temporal(0, capacity));
    if (hostRows) filled = filled.with(def.host, hostRows);
    return deviceRows ? filled.with(def.device, deviceRows) : filled;
  };
  // Accessors filled with the same values as the definition's, so a pipeline that reads both
  // binds each buffer once
  const members = def as unknown as Record<string, { pipe(fill: Inject): unknown }>;
  const gpu: Record<string, unknown> = {
    host: tgpu.accessor(def.host.schema, hostRows).$name(`${name}_host`),
    device: tgpu.accessor(def.device.schema, deviceRows).$name(`${name}_device`),
  };
  for (const key of [...Object.keys(writers), 'row', 'alive', 'span', 'slotOf']) {
    gpu[key] = members[key].pipe(fill);
  }
  return { capacity, gpu: gpu as GpuMembers<T>, inject: () => fill, live };
}

/** A table created with `history`, which keeps last frame's rows. */
export interface HistoryTable<T extends AnyTableDef> extends Omit<Table<T>, 'flush'> {
  /**
   * Uploads changes since the last flush, with the rows they replace, and records into `target`, a
   * frame or an encoder, a copy of the device rows. Call once per frame before passes that read the
   * table.
   */
  flush(target: Frame | TgpuCommandEncoder): void;
}

interface Part {
  readonly struct: d.WgslStruct<Props>;
  readonly stride: number;
  readonly buffer: TgpuBuffer<d.WgslArray> & StorageFlag;
  readonly gpu: GPUBuffer;
  readonly cpu: ArrayBuffer;
  readonly views: ByteViews;
  readonly template: Uint8Array<ArrayBuffer>;
}

interface FieldInfo {
  readonly part: Part;
  readonly schema: d.AnyWgslData;
  readonly offset: number;
  readonly device: boolean;
  /** Each device field has one bit in its row's dirty mask: `bit` of the mask's word `word`. */
  readonly word: number;
  readonly bit: number;
  readonly write: Writer;
}

/**
 * Allocates GPU buffers and a CPU copy of host rows. Throws unless capacity is an integer in [1,
 * 2^20].
 *
 * @param def the definition its shaders were written against, from `table.define`
 * @returns a table you destroy
 */
export function create<T extends AnyTableDef>(
  root: TgpuRoot,
  def: T,
  options: Options<T> & { readonly history: true },
): HistoryTable<T>;
export function create<T extends AnyTableDef>(
  root: TgpuRoot,
  def: T,
  options: Options<T>,
): Table<T>;
export function create<T extends AnyTableDef>(
  root: TgpuRoot,
  def: T,
  options: Options<T>,
): Table<T> {
  const { capacity, history = false } = options;
  if (!Number.isInteger(capacity) || capacity < 1 || capacity > MAX_CAPACITY) {
    throw new RangeError(`A table's capacity must be an integer in [1, 2^20], got ${capacity}.`);
  }

  const slotBits = slotBitsOf(capacity);
  const slotMask = (1 << slotBits) - 1;
  const lastGeneration = -1 >>> slotBits;

  const parts = def['~parts'];
  const { name } = parts;
  const defaults: Record<string, unknown> = { ...parts.defaults, ...options.defaults };
  const { queue } = root.device;

  // With `history`, last frame's rows follow the current ones in the same buffer
  const kept = history ? capacity * 2 : capacity;
  const storage = (struct: d.WgslStruct<Props>, label: string, length: number) =>
    root
      // Cast the generic struct so TypeGPU can check its storage usage
      .createBuffer(d.arrayOf(struct as unknown as d.WgslStruct<{ x: d.U32 }>, length))
      .$usage('storage')
      .$name(label) as unknown as Part['buffer'];
  const makePart = (struct: d.WgslStruct<Props> | undefined, label: string): Part | undefined => {
    if (!struct) return undefined;
    const stride = d.sizeOf(struct);
    const cpu = new ArrayBuffer(stride * kept);
    const buffer = storage(struct, label, kept);
    const template = new Uint8Array(stride);
    return {
      struct,
      stride,
      buffer,
      gpu: root.unwrap(buffer),
      cpu,
      views: byteViews(cpu),
      template,
    };
  };

  const host = makePart(parts.host, `${name}_host`);
  const device = makePart(parts.device, `${name}_device`);
  // WebGPU copies within a buffer only through another
  const scratch =
    history && device ? storage(device.struct, `${name}_scratch`, capacity) : undefined;

  const words = Math.ceil(capacity / 32);
  const liveBits = new Uint32Array(words);
  const fullWords = new Uint32Array(Math.ceil(words / 32));
  let firstOpenGroup = 0;

  // Start generations above 0 so zeroed fields never hold live ids, and at a different value in
  // each table of a definition so an id from another table reads as stale
  const firstGeneration = 1 + ((Math.imul(parts.tables++, 0x9e3779b9) >>> 0) % lastGeneration);
  const generations = new Uint32Array(capacity).fill(firstGeneration);

  const liveBuffer = root
    .createBuffer(d.arrayOf(d.u32, words))
    .$usage('storage')
    .$name(`${name}_live`);
  const liveGpu = root.unwrap(liveBuffer);
  const spanUniform = root.createUniform(d.u32).$name(`${name}_span`);
  const spanGpu = root.unwrap(spanUniform.buffer);
  const spanValue = new Uint32Array(1);

  let count = 0;
  let high = 0;

  const destroy = () => {
    leave();
    for (const buffer of [host?.buffer, device?.buffer, scratch, liveBuffer]) buffer?.destroy();
  };

  // Host rows written since the last flush. Clean host rows match the GPU, so a flush uploads
  // runs that bridge gaps of clean rows, bounding the number of `writeBuffer` calls
  const hostGap = host ? Math.ceil(HOST_GAP / host.stride) : 0;
  const hostDirty = new Uint8Array(host ? kept : 0);
  const hostSlots = new Uint32Array(host ? kept : 0);
  let hostCount = 0;
  let liveLow = words;
  let liveHigh = -1;
  let spanDirty = false;

  // With `history`, the CPU writes last frame's host rows too, at `capacity` and above: `sent`
  // holds what the last flush uploaded, and the rows it moved reach last frame's once it submits
  const sent = new Uint8Array(history && host ? capacity * host.stride : 0);
  const moved = new Uint32Array(history && host ? capacity : 0);
  const isMoved = new Uint8Array(moved.length);
  const fresh = new Uint8Array(moved.length);
  let movedCount = 0;
  let submitted = false;
  const settle = (outcome: Outcome) => {
    if (outcome === 'submitted') submitted = true;
  };
  // The frame that last kept history, and how many of its device rows it copied
  let keptIn: object | undefined;
  let copied = 0;

  // Each row has one dirty bit per device field, in as many 32-bit words as the fields need. A new
  // row marks every field, so it uploads whole
  const deviceFields = device ? Object.keys(device.struct.propTypes).length : 0;
  const maskWords = Math.ceil(deviceFields / 32);
  const full = new Uint32Array(maskWords).fill(ALL);
  if (deviceFields % 32 !== 0) full[maskWords - 1] = ALL >>> (32 - (deviceFields % 32));
  const dirty = new Uint32Array(capacity * maskWords);
  // A device field's bytes run to the next field's start, so written fields side by side upload
  // as one run across their padding. The last field runs to the end of the row
  const bounds = new Uint32Array(deviceFields + 1);
  const dirtySlots = new Uint32Array(device ? capacity : 0);
  let dirtyCount = 0;

  const fieldInfo: Record<string, FieldInfo> = {};
  for (const [part, isDevice] of [
    [host, false],
    [device, true],
  ] as const) {
    if (!part) continue;
    const offsets = offsetsOf(part.struct);
    const template = byteViews(part.template.buffer);

    Object.entries(part.struct.propTypes).forEach(([key, schema], index) => {
      const info: FieldInfo = {
        part,
        schema,
        offset: offsets[key],
        device: isDevice,
        word: index >>> 5,
        bit: 1 << (index & 31),
        write: parts.writers[key],
      };

      fieldInfo[key] = info;
      if (defaults[key] !== undefined) info.write(template, info.offset, defaults[key]);
      if (isDevice) bounds[index] = info.offset;
    });
  }
  if (device) bounds[deviceFields] = device.stride;

  const isLive = (slot: number) => ((liveBits[slot >>> 5] >>> (slot & 31)) & 1) === 1;

  const liveSlot = (id: number) => {
    const slot = id & slotMask;
    return slot < capacity && generations[slot] === id >>> slotBits && isLive(slot) ? slot : -1;
  };

  const slotOfId = (id: number) => {
    const slot = liveSlot(id);
    if (slot < 0) {
      throw new Error(`Row id ${id} is stale: its row was removed, or it is from another table.`);
    }

    return slot;
  };

  const idOf = (slot: number) => (((generations[slot] << slotBits) | slot) >>> 0) as RowId<T>;

  const markLive = (word: number) => {
    if (word < liveLow) liveLow = word;
    if (word > liveHigh) liveHigh = word;
  };

  const markHost = (slot: number) => {
    if (hostDirty[slot] !== 0) return;
    hostDirty[slot] = 1;
    hostSlots[hostCount++] = slot;
  };

  /** The nearest written host row within `hostGap` rows past `slot` in direction `step`, or -1. */
  const nearHost = (slot: number, step: 1 | -1) => {
    for (let k = 1; k <= hostGap; k++) {
      const next = slot + k * step;
      if (next < 0 || next >= kept) return -1;
      if (hostDirty[next] !== 0) return next;
    }
    return -1;
  };

  const isClean = (slot: number) => {
    for (let at = slot * maskWords, end = at + maskWords; at < end; at++) {
      if (dirty[at] !== 0) return false;
    }
    return true;
  };

  const markDevice = (slot: number, word: number, bit: number) => {
    if (isClean(slot)) dirtySlots[dirtyCount++] = slot;
    dirty[slot * maskWords + word] |= bit;
  };

  /** Uploads `[start, end)` of a part's CPU copy. */
  const upload = (part: Part, start: number, end: number) =>
    queue.writeBuffer(part.gpu, start, part.cpu, start, end - start);

  // The upload being gathered. A run that starts where it ends joins it, so an upload never
  // rewrites a field that a kernel owns
  let runStart = 0;
  let runEnd = 0;
  const run = (start: number, end: number) => {
    if (start !== runEnd) {
      if (runEnd > runStart) upload(device!, runStart, runEnd);
      runStart = start;
    }
    runEnd = end;
  };

  /** Adds the runs of written device fields in `slot`, and marks the row clean. */
  const runsOf = (slot: number, stride: number) => {
    const row = slot * stride;
    for (let word = 0; word < maskWords; word++) {
      const at = slot * maskWords + word;
      let mask = dirty[at];
      dirty[at] = 0;
      while (mask !== 0) {
        const low = 31 - Math.clz32(mask & -mask);
        const above = ~(mask >>> low);
        const length = above === 0 ? 32 : 31 - Math.clz32(above & -above);
        const field = word * 32 + low;
        run(row + bounds[field], row + bounds[field + length]);
        mask = low + length < 32 ? mask & (-1 << (low + length)) : 0;
      }
    }
  };

  const writeFields = (slot: number, values: Record<string, unknown>) => {
    for (const key in values) {
      const value = values[key];
      const info = fieldInfo[key];
      if (value === undefined || !info) continue;

      const offset = slot * info.part.stride + info.offset;
      info.write(info.part.views, offset, value);

      if (!info.device) markHost(slot);
      else markDevice(slot, info.word, info.bit);
    }
  };

  const allocate = () => {
    for (let s = firstOpenGroup; s < fullWords.length; s++) {
      const notFull = ~fullWords[s];
      if (notFull === 0) continue;
      const word = (s << 5) | (31 - Math.clz32(notFull & -notFull));
      if (word >= words) break;

      const free = ~liveBits[word];
      const slot = (word << 5) | (31 - Math.clz32(free & -free));
      if (slot >= capacity) break;
      liveBits[word] |= 1 << (slot & 31);

      if (liveBits[word] === 0xffffffff || (word === words - 1 && slot === capacity - 1)) {
        fullWords[s] |= 1 << (word & 31);
      }

      firstOpenGroup = fullWords[s] === 0xffffffff ? s + 1 : s;
      markLive(word);
      return slot;
    }

    throw new Error(`The table is full (capacity ${capacity}).`);
  };

  const release = (slot: number) => {
    const word = slot >>> 5;
    const group = word >>> 5;
    liveBits[word] &= ~(1 << (slot & 31));
    fullWords[group] &= ~(1 << (word & 31));
    firstOpenGroup = Math.min(firstOpenGroup, group);
    generations[slot] = generations[slot] === lastGeneration ? 1 : generations[slot] + 1;
    markLive(word);
    count -= 1;

    if (slot + 1 === high) {
      while (high > 0 && !isLive(high - 1)) high--;
      spanDirty = true;
    }
  };

  /** Writes last frame's host rows, from what the last submitted frame uploaded. */
  const keepHost = ({ views: { bytes }, stride }: Part, starts: boolean) => {
    if (starts && submitted) {
      submitted = false;
      for (let k = 0; k < movedCount; k++) {
        const slot = moved[k];
        const at = slot * stride;
        bytes.set(sent.subarray(at, at + stride), (capacity + slot) * stride);
        markHost(capacity + slot);
        isMoved[slot] = 0;
        if (fresh[slot] === FLUSHED) fresh[slot] = 0;
      }
      movedCount = 0;
    }
    for (let k = 0, written = hostCount; k < written; k++) {
      const slot = hostSlots[k];
      if (slot >= capacity) continue;
      const at = slot * stride;
      const row = bytes.subarray(at, at + stride);
      sent.set(row, at);
      if (fresh[slot] !== 0) {
        fresh[slot] = FLUSHED;
        bytes.set(row, (capacity + slot) * stride);
        markHost(capacity + slot);
      }
      if (isMoved[slot] === 0) moved[movedCount++] = slot;
      isMoved[slot] = 1;
    }
  };

  /** Copies the device rows this frame has not copied yet to last frame's, before kernels move them. */
  const keepDevice = (part: Part, carrier: Part['buffer'], encoder: GPUCommandEncoder) => {
    if (copied >= high) return;
    const through = root.unwrap(carrier);
    const from = copied * part.stride;
    const size = high * part.stride - from;
    encoder.copyBufferToBuffer(part.gpu, from, through, from, size);
    encoder.copyBufferToBuffer(through, from, part.gpu, capacity * part.stride + from, size);
    copied = high;
  };

  const flush = (target?: Frame | TgpuCommandEncoder) => {
    if (history) {
      if (!target) {
        throw new Error(
          `The table '${name}' keeps history and needs the frame when you flush it. Call \`flush(frame)\`.`,
        );
      }
      const starts = keptIn !== identityOf(target);
      keptIn = identityOf(target);
      if (starts) copied = 0;
      if (host) keepHost(host, starts);
      if (device && scratch) keepDevice(device, scratch, root.unwrap(encoderOf(target)));
      onSettle(target, settle);
    }

    if (host) {
      for (let i = 0; i < hostCount; i++) {
        let first = hostSlots[i];
        if (hostDirty[first] === 0) continue;

        for (let near = nearHost(first, -1); near >= 0; near = nearHost(first, -1)) first = near;
        let last = first;
        for (let near = nearHost(last, 1); near >= 0; near = nearHost(last, 1)) last = near;

        hostDirty.fill(0, first, last + 1);
        upload(host, first * host.stride, (last + 1) * host.stride);
      }
      hostCount = 0;
    }

    if (device) {
      for (let i = 0; i < dirtyCount; i++) {
        let slot = dirtySlots[i];
        if (isClean(slot)) continue;

        // Walk written rows side by side in order, so their runs that meet upload as one
        while (slot > 0 && !isClean(slot - 1)) slot--;
        for (; slot < capacity && !isClean(slot); slot++) runsOf(slot, device.stride);
      }
      if (runEnd > runStart) upload(device, runStart, runEnd);
      runStart = runEnd = 0;
      dirtyCount = 0;
    }

    if (liveHigh >= liveLow) {
      const start = liveLow * 4;
      queue.writeBuffer(liveGpu, start, liveBits.buffer, start, (liveHigh + 1) * 4 - start);
      liveLow = words;
      liveHigh = -1;
    }

    if (spanDirty) {
      spanValue[0] = high;
      queue.writeBuffer(spanGpu, 0, spanValue);
      spanDirty = false;
    }
  };

  const handles: Record<string, unknown> = {};
  for (const [key, info] of Object.entries(fieldInfo)) {
    handles[key] = fieldHandle(info, slotOfId, markHost, markDevice);
  }

  const buffers: Table<T>['buffers'] = {
    capacity,
    host: host?.buffer as Table<T>['buffers']['host'],
    device: device?.buffer as Table<T>['buffers']['device'],
    live: liveBuffer,
    span: spanUniform,
  };
  const bits = liveBuffer.as('readonly');
  const test = {
    alive: (i: number) => {
      'use gpu';
      return i < spanUniform.$ && ((bits.$[i >>> 5] >>> (i & 31)) & 1) === 1;
    },
    span: () => {
      'use gpu';
      return spanUniform.$;
    },
  };
  const population: Rows<T> = bindRows(
    def,
    buffers.host,
    buffers.device,
    test,
    () => live,
    capacity,
    history,
  );
  const pulled = !history && options.upload !== 'manual';
  const leave = pulled ? join(root, { flush }) : () => {};
  const live: Slots = {
    capacity,
    alive: population.gpu.alive,
    span() {
      if (pulled) flush();
      return high;
    },
  };

  return {
    get count() {
      return count;
    },

    get span() {
      return high;
    },

    ...population,
    fields: handles as Fields<T>,
    buffers,

    add(values) {
      const slot = allocate();
      count += 1;

      if (slot >= high) {
        high = slot + 1;
        spanDirty = true;
      }

      if (host) {
        host.views.bytes.set(host.template, slot * host.stride);
        markHost(slot);
        if (history) fresh[slot] = ADDED;
      }

      if (device) {
        device.views.bytes.set(device.template, slot * device.stride);
        for (let word = 0; word < maskWords; word++) markDevice(slot, word, full[word]);
      }

      if (values) {
        try {
          writeFields(slot, values as Record<string, unknown>);
        } catch (error) {
          release(slot);
          throw error;
        }
      }
      return idOf(slot);
    },

    remove(id) {
      release(slotOfId(id));
    },

    clear() {
      for (let slot = 0; slot < high; slot++) {
        if (isLive(slot)) release(slot);
      }
    },

    has(id) {
      return liveSlot(id) >= 0;
    },

    write(id, values) {
      writeFields(slotOfId(id), values as Record<string, unknown>);
    },

    slotOf: slotOfId,

    idAt(slot) {
      if (slot >= capacity || !isLive(slot)) {
        throw new Error(`Slot ${slot} holds no row.`);
      }
      return idOf(slot);
    },

    flush,
    destroy,
    [Symbol.dispose]: destroy,
  };
}

function fieldHandle(
  info: FieldInfo,
  slotOfId: (id: number) => number,
  markHost: (slot: number) => void,
  markDevice: (slot: number, word: number, bit: number) => void,
) {
  const { part, schema, word, bit } = info;
  const { views, stride } = part;
  const scalar = scalarOf(schema);
  const components = componentsOf(schema);

  const touch = info.device
    ? (slot: number) => markDevice(slot, word, bit)
    : (slot: number) => markHost(slot);

  const handle: Record<string, unknown> = {
    write(id: number, value: unknown) {
      const slot = slotOfId(id);
      info.write(views, slot * stride + info.offset, value);
      touch(slot);
    },
  };

  if (!scalar) return handle;

  // Named components avoid allocating an argument array for each set
  handle.set = (id: number, x: number, y: number, z: number, w: number) => {
    const slot = slotOfId(id);
    const offset = slot * stride + info.offset;
    writeScalar(views, scalar, offset, x);
    if (components > 1) writeScalar(views, scalar, offset + 4, y);
    if (components > 2) writeScalar(views, scalar, offset + 8, z);
    if (components > 3) writeScalar(views, scalar, offset + 12, w);
    touch(slot);
  };

  if (info.device) return handle;

  const at = (id: number) => slotOfId(id) * stride + info.offset;
  handle.get =
    components === 1
      ? (id: number) => readScalar(views, scalar, at(id))
      : (id: number, out: Record<number, number>) => {
          const offset = at(id);
          for (let i = 0; i < components; i++) out[i] = readScalar(views, scalar, offset + i * 4);
          return out;
        };

  return handle;
}
