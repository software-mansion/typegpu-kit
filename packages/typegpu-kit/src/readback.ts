import {
  d,
  readFromArrayBuffer,
  std,
  tgpu,
  type StorageFlag,
  type TgpuBuffer,
  type TgpuCommandEncoder,
  type TgpuRoot,
} from 'typegpu';
import { cadence } from './clock.ts';
import { encoderOf, identityOf, onSettle, type Frame, type Outcome } from './frames.ts';
import type { Inject } from './inject.ts';
import { join } from './scope.ts';
import { staging } from './staging.ts';

export interface Options {
  /**
   * Sets the number of staging buffers. Must be an integer above 0. Captures are skipped while all
   * buffers are mapping. Default 3.
   */
  readonly staging?: number;
  /**
   * Also captures for `latest` this many times per second on average, in the frame closest to each
   * tick. Without a rate, only
   * `next()` and `request` cause captures. Default none.
   */
  readonly hz?: number;
}

export interface DecodeOptions<S extends d.AnyWgslData, T> extends Options {
  /**
   * Converts the source buffer value, read by its schema, to the value returned by `next` and
   * `latest`, such as a candidate index or `null`. If it throws, reads for that copy fail with the
   * error.
   * @cpu
   */
  readonly decode: (value: d.Infer<S>) => T;
}

interface Range {
  /** Copies from this many bytes into the buffer, a multiple of 4. Default 0. */
  readonly offset?: number;
  /** Copies this many bytes, a multiple of 4. Default the rest of the buffer after `offset`. */
  readonly size?: number;
}

interface ArrayType {
  readonly BYTES_PER_ELEMENT: number;
  new (buffer: ArrayBuffer): ArrayBufferView;
}

export interface TypedOptions<A extends ArrayType> extends Options, Range {
  /** Reads a new typed array. Both byte counts must also be multiples of its element size. */
  readonly as: A;
}

export interface BytesOptions<T = ArrayBuffer> extends Options, Range {
  /** Reads the copied bytes without decoding them through the buffer's schema. */
  readonly bytes: true;
  /**
   * Converts the copied bytes to the value returned by `next` and `latest`, such as typed arrays of
   * your own. The bytes are valid only during the call, so copy what you keep. If it throws, reads
   * for that copy fail with the error. Required for a result other than an `ArrayBuffer`. Default a
   * copy of the bytes.
   * @cpu
   */
  readonly decode?: (bytes: ArrayBuffer) => T;
}

export interface Readback<T> extends Disposable {
  /** Reports the latest value read, or undefined before the first read and after `reset`. */
  readonly latest: T | undefined;
  /** Gives the frame index for `latest`, or -1 before a read. */
  readonly latestFrame: number;
  /**
   * Returns `latest` once per completed copy, then undefined until the next copy completes. Each
   * value goes to one caller. Callers sharing a readback split the values between them.
   */
  take(): T | undefined;
  /**
   * Returns a promise for the value from the next capture, and requests that capture. Promises
   * asked for before one capture share its copy. Rejects if mapping fails or the reader is
   * destroyed first. Waits indefinitely without a capture. In a coroutine, wait with
   * `yield* coroutines.until(probe.next())`.
   */
  next(): Promise<T>;
  /**
   * Requests a copy at the next capture for `latest` and `take()`, without a promise. Use for
   * buffers written on demand, such as a tap pick. If all staging buffers are mapping, keeps the
   * request for the next capture.
   */
  request(): void;
  /**
   * Records a copy when a `next()` is waiting, a request is pending or the capture rate is due. Maps
   * the copy after submission. Call after the pass that writes the buffer. A second call in the
   * same frame does nothing.
   */
  capture(frame: Frame): void;
  /**
   * Clears `latest` and discards results from copies already recorded, such as after resetting the
   * source buffer. Reads waiting on those copies move to the next capture. With a frame, applies
   * when its encoder submits and keeps copies recorded after the reset.
   */
  reset(frame?: Frame): void;
  /** Destroys the staging buffers and rejects the reads still waiting. */
  destroy(): void;
}

interface Reader<T> {
  resolve(value: T): void;
  reject(error: unknown): void;
}

interface Copy<T> {
  sequence: number;
  frame: number;
  /** Keeps a request pending if the frame that captured it never submits. */
  requested: boolean;
  readonly readers: Reader<T>[];
}

const destroyedError = () => new Error('The readback was destroyed.');

/**
 * Copies a buffer, or a range of its bytes, to the CPU without stalling, using a ring of staging
 * buffers. Records one copy per capture. Throws unless `staging` is an integer above 0, `hz`, when
 * set, is finite and above 0, and `offset` and `size` are multiples of 4 that fit the buffer.
 *
 * @owns staging buffers, a buffer with counters: one buffer per staging slot, three by default,
 * plus the counters when you create them
 * @records One copy per source and one map after submission. Capture counters after adding to
 * them. In frame mode each capture clears the counters after copying.
 * @param source the buffer it copies
 * @returns a reader you capture into and destroy
 */
export function create<S extends d.AnyWgslData, A extends ArrayType>(
  root: TgpuRoot,
  source: TgpuBuffer<S>,
  options: TypedOptions<A>,
): Readback<InstanceType<A>>;
export function create<S extends d.AnyWgslData>(
  root: TgpuRoot,
  source: TgpuBuffer<S>,
  options: BytesOptions,
): Readback<ArrayBuffer>;
export function create<S extends d.AnyWgslData, T>(
  root: TgpuRoot,
  source: TgpuBuffer<S>,
  options: BytesOptions<T> & { readonly decode: (bytes: ArrayBuffer) => T },
): Readback<T>;
export function create<S extends d.AnyWgslData, T>(
  root: TgpuRoot,
  source: TgpuBuffer<S>,
  options: DecodeOptions<S, T>,
): Readback<T>;
export function create<S extends d.AnyWgslData>(
  root: TgpuRoot,
  source: TgpuBuffer<S>,
  options?: Options & { readonly bytes?: false },
): Readback<d.Infer<S>>;
export function create(
  root: TgpuRoot,
  source: Source,
  options: Options & Reading = {},
): Readback<unknown> {
  const { size, record, read } = partOf(root, source, options);
  return createReader(root, size, options, record, read);
}

type Source = TgpuBuffer<d.AnyWgslData>;

interface Reading extends Range {
  readonly as?: ArrayType;
  readonly bytes?: boolean;
  readonly decode?: (value: never) => unknown;
}

/** One source's share of a staging buffer, which starts at byte `at`. */
function partOf(root: TgpuRoot, source: Source, options: Reading, at = 0) {
  const { as, bytes, decode } = options;
  const length = d.sizeOf(source.dataType);
  const padded = Math.ceil(length / 4) * 4;
  const { offset = 0, size = (as ? length : padded) - offset } = options;
  // A buffer you wrap can end before the padding
  const held = padded === length ? length : Math.min(padded, root.unwrap(source).size);
  const unit = Math.max(4, as?.BYTES_PER_ELEMENT ?? 4);
  if (offset % unit !== 0 || size % unit !== 0 || offset < 0 || size <= 0 || offset + size > held) {
    throw new RangeError(
      `A readback's offset and size must be multiples of ${unit} bytes and fit in the ${held}-byte buffer. Got offset ${offset} and size ${size}.`,
    );
  }

  return {
    size,
    record(encoder: GPUCommandEncoder, staged: GPUBuffer) {
      encoder.copyBufferToBuffer(root.unwrap(source), offset, staged, at, size);
    },
    read(mapped: ArrayBuffer): unknown {
      if (as) return new as(mapped.slice(at, at + size));
      if (bytes && !decode) return mapped.slice(0);
      const own = at > 0 ? mapped.slice(at, at + size) : mapped;
      const value = bytes ? own : readFromArrayBuffer(own, source.dataType);
      return decode ? decode(value as never) : value;
    },
  };
}

type Entry = Source | (Range & { readonly source: Source; readonly as: ArrayType });
type Values<B> = {
  [K in keyof B]: B[K] extends TgpuBuffer<infer S>
    ? d.Infer<S>
    : B[K] extends { as: infer A extends ArrayType }
      ? InstanceType<A>
      : never;
};

/**
 * Reads named buffers together, through one staging buffer and one map. A buffer gives its schema
 * value and a range with `as` gives a typed array.
 *
 * @param sources the buffers and typed ranges to copy
 * @returns a reader you capture into and destroy
 */
export function batch<B extends Record<string, Entry>>(
  root: TgpuRoot,
  sources: B,
  options: Options = {},
): Readback<Values<B>> {
  let size = 0;
  const parts = Object.entries(sources).map(([name, entry]) => {
    const part =
      'source' in entry ? partOf(root, entry.source, entry, size) : partOf(root, entry, {}, size);
    size += part.size;
    return { name, ...part };
  });
  if (size === 0) throw new RangeError('A readback batch needs at least one buffer.');

  return createReader(
    root,
    size,
    options,
    (encoder, staged) => {
      for (const part of parts) part.record(encoder, staged);
    },
    (mapped) =>
      Object.fromEntries(parts.map(({ name, read }) => [name, read(mapped)])) as Values<B>,
  );
}

function createReader<T>(
  root: TgpuRoot,
  size: number,
  options: Options,
  record: (encoder: GPUCommandEncoder, staged: GPUBuffer) => void,
  decode: (mapped: ArrayBuffer) => T,
): Readback<T> {
  const { staging: slots = 3, hz } = options;
  if (!Number.isInteger(slots) || slots < 1) {
    throw new RangeError(`staging must be an integer above 0, got ${slots}.`);
  }
  const rate = hz === undefined ? undefined : cadence({ hz });

  let latest: T | undefined;
  let latestFrame = -1;
  let latestSequence = -1;
  let takenSequence = -1;
  let sequence = 0;
  // The first copy recorded after the last reset
  let valid = 0;
  let requested = false;
  // The newest discarded copy still due, unless a later reset invalidates it
  let retry = -1;
  let destroyed = false;
  // Count frame time even when captures are skipped
  let counted = 0;

  // Promises wait here until a capture. Unsubmitted copies return their readers here
  const waiting: Reader<T>[] = [];

  const copies = Array.from({ length: slots }, (): Copy<T> => ({
    sequence: -1,
    frame: -1,
    requested: false,
    readers: [],
  }));

  const handBack = (copy: Copy<T>) => {
    for (let i = 0; i < copy.readers.length; i++) waiting.push(copy.readers[i]);
    copy.readers.length = 0;
  };

  const ring = staging(root, {
    size,
    slots,
    record,

    read(i, mapped) {
      const copy = copies[i];
      if (copy.sequence < valid) return;

      const value = decode(mapped);
      if (destroyed || copy.sequence < valid) return;
      if (copy.sequence > latestSequence) {
        latest = value;
        latestFrame = copy.frame;
        latestSequence = copy.sequence;
      }

      for (let k = 0; k < copy.readers.length; k++) copy.readers[k].resolve(value);
      copy.readers.length = 0;
    },

    failed(i, error) {
      const copy = copies[i];
      for (let k = 0; k < copy.readers.length; k++) copy.readers[k].reject(error);
      copy.readers.length = 0;
    },

    dropped(i) {
      const copy = copies[i];
      handBack(copy);
      // A copy from before a reset was not going to count, so there is nothing to recapture
      if (copy.sequence < valid) return;
      if (copy.requested) requested = true;
      if (rate) retry = Math.max(retry, copy.sequence);
    },
  });

  const reset = (boundary: number, outcome: Outcome) => {
    if (outcome === 'discarded' || boundary < valid) return;
    valid = boundary;
    for (const copy of copies) if (copy.sequence < valid) handBack(copy);
    if (latestSequence >= valid) return;
    latest = undefined;
    latestFrame = -1;
  };

  const destroy = () => {
    if (destroyed) return;
    destroyed = true;
    leave();
    ring.destroy();
    const error = destroyedError();
    for (const reader of waiting) reader.reject(error);
    waiting.length = 0;
    for (const copy of copies) {
      for (const reader of copy.readers) reader.reject(error);
      copy.readers.length = 0;
    }
  };
  const leave = join(root, { destroy });

  return {
    get latest() {
      return latest;
    },

    get latestFrame() {
      return latestFrame;
    },

    take() {
      if (latest === undefined || takenSequence === latestSequence) return undefined;
      takenSequence = latestSequence;
      return latest;
    },

    next() {
      if (destroyed) return Promise.reject(destroyedError());
      return new Promise<T>((resolve, reject) => {
        waiting.push({ resolve, reject });
      });
    },

    request() {
      requested = true;
    },

    capture(frame) {
      if (destroyed) return;
      const i = ring.take(frame);
      if (i < 0) return;

      let scheduled = false;
      if (rate) {
        scheduled = rate.due(Math.max(0, frame.time - counted));
        counted = frame.time;
      }
      if (!scheduled && retry < valid && !requested && waiting.length === 0) return;

      ring.copy(frame, i);
      const copy = copies[i];
      copy.sequence = sequence++;
      copy.frame = frame.index;
      copy.requested = requested;
      requested = false;
      retry = -1;

      for (let k = 0; k < waiting.length; k++) copy.readers.push(waiting[k]);
      waiting.length = 0;
    },

    reset(frame) {
      const boundary = sequence;
      if (frame) onSettle(frame, (outcome) => reset(boundary, outcome));
      else reset(boundary, 'submitted');
    },

    destroy,
    [Symbol.dispose]: destroy,
  };
}

export type CounterSchema = d.WgslArray<d.Atomic<d.U32>>;

export interface CountersOptions {
  /** Selects accumulated counters or counters for individual frames. Default `'total'`. */
  readonly per?: 'total' | 'frame';
  /** Reads counters for `take` and `latest` this many times per second on average. Default 30. */
  readonly hz?: number;
  /** Sets the number of readback staging buffers. Default 3. */
  readonly staging?: number;
}

/** Maps each counter name to its count. */
export type Counts<K extends string> = { readonly [name in K]: number };

export interface Counters<K extends string> extends Disposable {
  /** Lists the counter names in the order they were given. */
  readonly names: readonly K[];
  /** Fills `add` with these counters, as its default does. */
  inject(): Inject;
  /**
   * Adds `amount` to a counter atomically in any shader, such as `contacts.add.stomps(1)`.
   */
  readonly add: { readonly [name in K]: (amount: number) => void };
  /** Stores one `u32` per counter, in the order of `names`. */
  readonly buffer: TgpuBuffer<CounterSchema> & StorageFlag;
  /**
   * Reports the latest counts read back. In total mode, these are totals since the last `clear`.
   * In frame mode, they are counts from one captured frame. Undefined before the first read.
   * Reuses one object and updates it in place.
   */
  readonly latest: Counts<K> | undefined;
  /**
   * Copies counters when a read is due, then clears them in frame mode. Record after the passes
   * that add.
   */
  capture(frame: Frame): void;
  /**
   * Returns the increase in each counter since the last `take`, or the captured counts in frame
   * mode. Returns each read once, then undefined until the next read arrives. Reuses one object
   * and updates it in place.
   */
  take(): Counts<K> | undefined;
  /**
   * Resets all counters to 0, recorded into `target`, a frame or an encoder. Record before the
   * passes that add. A frame drops earlier reads when its encoder submits.
   */
  clear(target: Frame | TgpuCommandEncoder): void;
  /** Destroys the counters and readback. */
  destroy(): void;
}

/**
 * Keeps a counter for each named kind of event, and no details of one. Kernels add hits, kills,
 * pickups or other events, and the CPU receives the increases a frame or two later. Requires at
 * least one name, with no duplicates. Throws if names are invalid, `hz` is not finite and above 0, or
 * `staging` is not an integer above 0.
 *
 * @injects member `add`, which adds to its own counters in any pipeline
 * @binds 1 storage: `add`, the counters
 * @param names one counter each
 * @returns a set of counters you destroy
 */
export function counters<const K extends string>(
  root: TgpuRoot,
  names: readonly K[],
  options: CountersOptions = {},
): Counters<K> {
  const { hz = 30, staging: slots = 3, per = 'total' } = options;
  if (names.length === 0 || new Set(names).size !== names.length) {
    throw new RangeError(
      `readback.counters requires at least one name, with no duplicates. Got ${names.join(', ') || 'none'}.`,
    );
  }

  const countersBuffer = root
    .createBuffer(d.arrayOf(d.atomic(d.u32), names.length))
    .$usage('storage');

  // An accessor per set, filled with its own counters, so one kernel can add to several sets
  const counting = countersBuffer.as('mutable');
  const counts = tgpu.mutableAccessor(d.arrayOf(d.atomic(d.u32)), counting);
  const inject: Inject = (cfg) => cfg.with(counts, counting);

  const adder = (index: number) => {
    const add = (amount: number) => {
      'use gpu';
      std.atomicAdd(counts.$[index], d.u32(amount));
    };

    return add;
  };
  const add = Object.fromEntries(names.map((name, i) => [name, adder(i)])) as Counters<K>['add'];

  const result = create(root, countersBuffer, { hz, staging: slots });

  const seen = new Uint32Array(names.length);
  const gains = Object.fromEntries(names.map((name) => [name, 0])) as Record<K, number>;
  const totals = Object.fromEntries(names.map((name) => [name, 0])) as Record<K, number>;
  const captured = new WeakSet<object>();
  const restart = (outcome: Outcome = 'submitted') => {
    if (outcome === 'submitted') seen.fill(0);
  };

  const destroy = () => {
    countersBuffer.destroy();
    result.destroy();
  };

  return {
    names,
    inject: () => inject,
    add,
    buffer: countersBuffer,

    get latest() {
      const read = result.latest;
      if (!read) return undefined;

      for (let i = 0; i < names.length; i++) totals[names[i]] = read[i];
      return totals;
    },

    capture(frame) {
      const tick = identityOf(frame);
      if (captured.has(tick)) return;
      captured.add(tick);
      result.capture(frame);
      if (per === 'frame') countersBuffer.clear(frame.encoder);
    },

    take() {
      const latest = result.take();
      if (!latest) return undefined;

      // Counter differences must wrap like the u32 totals
      for (let i = 0; i < names.length; i++) {
        gains[names[i]] = per === 'frame' ? latest[i] : (latest[i] - seen[i]) >>> 0;
        seen[i] = latest[i];
      }

      return gains;
    },

    clear(target) {
      countersBuffer.clear(encoderOf(target));
      result.reset('encoder' in target ? target : undefined);
      onSettle(target, restart);
    },

    destroy,
    [Symbol.dispose]: destroy,
  };
}
