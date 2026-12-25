/**
 * Keeps the previous frame's state for motion vectors and reprojection. Code compiled with
 * `previously` reads the previous values supplied by `temporal` fills. `history.create` keeps
 * buffer state for those fills, and `history.texture` a texture that each frame draws from the last.
 *
 * @module
 * @owns 3 buffers, targets: current state, previous state and pending writes; a `history.texture`
 * owns two textures instead
 * @allocates on resize: both textures of a `history.texture`
 * @records `record` once a frame, before the passes and kernels that read or move the state;
 * `turn` before the pass that draws a `history.texture`.
 */

import {
  d,
  isTgpuFn,
  tgpu,
  writeToArrayBuffer,
  type StorageFlag,
  type TgpuAccessor,
  type TgpuBuffer,
  type TgpuCommandEncoder,
  type TgpuFn,
  type TgpuGenericFn,
  type TgpuMutableAccessor,
  type TgpuRoot,
  type UniformFlag,
} from 'typegpu';
import { encoderOf, identityOf, onSettle, type Frame, type Outcome } from './frames.ts';
import { byStage } from './inject.ts';
import * as targets from './targets.ts';

/** Selects which frame resolved code reads. `previously` resolves code with `'previous'`. */
export const epoch = /* @__PURE__ */ tgpu.slot<'current' | 'previous'>('current');

/**
 * Supplies `current` to an accessor, or `previous` in code compiled with `previously`. Use it as
 * `cfg.with(offsets, temporal(now, before))`. Accepts any accessor input, such as a current
 * constant and a previous uniform.
 *
 * @param current what the accessor holds in code compiled as is
 * @param previous the value supplied in code compiled with `previously`
 * @returns a fill for `cfg.with`
 */
export const temporal = <T>(current: T, previous: T): T =>
  // Accessors evaluate function fills while resolving the shader
  (() => (epoch.$ === 'previous' ? previous : current)) as T;

type AnyFn = (...args: never[]) => unknown;

const isGenericFn = (callback: unknown): callback is TgpuGenericFn<AnyFn> =>
  typeof callback === 'function' &&
  (callback as { readonly resourceType?: unknown }).resourceType === 'generic-function';

/**
 * Compiles `callback` to read previous values from accessors with `temporal` fills. Call it from
 * any `'use gpu'` function in any stage.
 *
 * @param callback a `'use gpu'` function or `tgpu.fn` that reads accessors `temporal` fills
 * @returns a function that reads them as they were last frame
 */
export function previously<F extends TgpuFn>(callback: F): F;
export function previously<F extends TgpuGenericFn<AnyFn>>(callback: F): F;
export function previously<F extends AnyFn>(callback: F): TgpuGenericFn<F>;
export function previously(callback: TgpuFn | TgpuGenericFn<AnyFn> | AnyFn) {
  if (isTgpuFn(callback)) return callback.with(epoch, 'previous');
  if (isGenericFn(callback)) return callback.with(epoch, 'previous');
  return tgpu.fn(callback).with(epoch, 'previous');
}

type Usage = 'uniform' | 'storage';

export interface Options<T extends d.AnyWgslData, U extends Usage> {
  /**
   * Selects the buffer usage. Use `uniform` for small CPU-written state, such as a clock, or
   * `storage` for arrays that kernels can also update. Default `storage`.
   */
  readonly usage?: U;
  /** Sets the initial state for both the current and previous frame. Default zeros. */
  readonly initial?: d.InferInput<T>;
}

type Flag<U extends Usage> = U extends 'uniform' ? UniformFlag : StorageFlag;

export interface History<T extends d.AnyWgslData, U extends Usage = 'storage'> extends Disposable {
  /**
   * Holds the current state, including pending writes applied by `record` and changes made by
   * kernels.
   */
  readonly current: TgpuBuffer<T> & Flag<U>;
  /** Holds the state from the previous frame, copied from `current` by the last `record`. */
  readonly previous: TgpuBuffer<T> & Flag<U>;
  /**
   * Fills an accessor with `current`, or `previous` in code compiled with `previously`. Storage
   * binds read-only in render pipelines and read-write in compute pipelines. This fill also works
   * with mutable accessors that kernels write through.
   */
  readonly reading: U extends 'uniform'
    ? TgpuAccessor.In<T>
    : TgpuAccessor.In<T> & TgpuMutableAccessor.In<T>;
  /** Queues a copy of `value` for the next `record` to apply. */
  write(value: d.InferInput<T>): void;
  /**
   * Copies the current state to `previous` on the first call in a frame, then applies pending
   * writes. Call before passes and kernels that read or update the state. A write without a following `record`
   * never becomes current, and a frame that does not submit leaves it for the next. A write after
   * `record` leaves the recorded frame as it was and waits for a record in a later submit.
   * A bare encoder counts as submitted immediately.
   */
  record(frame: Frame | TgpuCommandEncoder): void;
  /** Destroys the buffers. */
  destroy(): void;
}

const uniformly = (current: TgpuBuffer<d.AnyWgslData> & UniformFlag, previous: typeof current) =>
  temporal(current.as('uniform'), previous.as('uniform'));

const byStages = (current: TgpuBuffer<d.AnyWgslData> & StorageFlag, previous: typeof current) => {
  // Accessors evaluate function fills while resolving the shader
  const now = byStage(current) as unknown as () => unknown;
  const then = byStage(previous) as unknown as () => unknown;
  return () => (epoch.$ === 'previous' ? then() : now());
};

/**
 * Creates buffers for the current and previous state. `write` queues values until `record`
 * records copies into the frame encoder. This preserves the previous state, because CPU writes
 * reach the queue before submitted commands. A uniform history names its usage in the options,
 * as `{ usage: 'uniform' }`.
 *
 * @param schema the state, such as `d.arrayOf(Transform, 256)`
 * @returns a history you destroy
 */
export function create<T extends d.AnyWgslData>(
  root: TgpuRoot,
  schema: T,
  options?: Options<T, 'storage'>,
): History<T, 'storage'>;
export function create<T extends d.AnyWgslData, U extends Usage>(
  root: TgpuRoot,
  schema: T,
  options: Options<T, U> & { readonly usage: U },
): History<T, U>;
export function create<T extends d.AnyWgslData, U extends Usage>(
  root: TgpuRoot,
  schema: T,
  options: Options<T, U> = {},
): History<T, U> {
  const { usage = 'storage', initial } = options;

  // TypeScript cannot resolve TypeGPU's conditional usage and copy checks for generic T. Create
  // and copy buffers as general data, then expose their specific types
  const make = () => {
    const buffer = root.createBuffer(schema as d.AnyWgslData, initial);
    return (usage === 'uniform'
      ? buffer.$usage('uniform')
      : buffer.$usage('storage')) as unknown as TgpuBuffer<T> & UniformFlag & StorageFlag;
  };
  const current = make();
  const previous = make();
  const staged = make();
  const destroy = () => {
    current.destroy();
    previous.destroy();
    staged.destroy();
  };

  const reading = usage === 'uniform' ? uniformly(current, previous) : byStages(current, previous);
  const stagedGpu = root.unwrap(staged);
  const queue = root.device.queue;

  // Writes land in `bytes` and reach `staged` at a record, so a write after the record leaves the
  // recorded copy alone. Each write is a generation; one stays pending until the encoder that
  // copies it submits
  // Sized as the buffer, since a write takes whole words and halves can end mid-word
  const bytes = new ArrayBuffer(stagedGpu.size);
  let written = 0;
  let uploaded = 0;
  let landed = 0;
  // Keep the staging buffer unchanged until its recorded copy settles.
  let pending = false;
  let recorded: object | undefined;
  const settle = (outcome: Outcome) => {
    if (outcome === 'submitted') landed = uploaded;
    pending = false;
  };

  return {
    current,
    previous,
    // TypeScript cannot resolve the conditional fill types for generic T
    reading: reading as History<T, U>['reading'],

    write(value) {
      writeToArrayBuffer(bytes, schema, value);
      written += 1;
    },

    record(frame) {
      const encoder = encoderOf(frame);
      const tick = 'onSettle' in frame ? identityOf(frame) : undefined;
      if (!tick || recorded !== tick) {
        previous.copyFrom(current as never, encoder);
        recorded = tick;
      } else if (pending) return;
      if (landed === written) return;
      // An earlier copy in this encoder still reads `staged`, so a newer write waits for its submit
      if (!pending && uploaded !== written) {
        queue.writeBuffer(stagedGpu, 0, bytes);
        uploaded = written;
      }
      current.copyFrom(staged as never, encoder);
      if (pending) return;
      pending = true;
      onSettle(frame, settle);
    },

    destroy,
    [Symbol.dispose]: destroy,
  };
}

/** Holds a picture and the one before it, for passes that blend each frame with the last. */
export interface HistoryTexture<S extends targets.PersistentSpec> extends Disposable {
  /** Holds the picture of the last `turn`: draw it, then read it until the next. */
  readonly now: targets.Target<S>;
  /** Holds the picture before `now`. */
  readonly before: targets.Target<S>;
  /** Counts the turns whose frames submitted, for noise that differs from frame to frame. */
  readonly count: number;
  /** Fits both textures to their size, as `turn` does. */
  fit(): void;
  /**
   * Starts the next picture and returns whether `before` holds the last one. It does not on the
   * first turn, after a resize or a `reset`. A frame that is discarded turns back, so the next one
   * still builds on the last picture that a frame submitted.
   */
  turn(target: Frame | TgpuCommandEncoder): boolean;
  /** Forgets the last picture, such as after a camera cut. */
  reset(): void;
  /** Destroys both textures. */
  destroy(): void;
}

/**
 * Creates two textures that take turns, so a pass can read the last picture while it draws the next.
 *
 * @param size the size both follow
 * @param spec the spec of both, as `targets.create` takes it
 * @returns a picture you turn once per recording and destroy
 */
export function texture<const S extends targets.PersistentSpec>(
  root: TgpuRoot,
  size: targets.SizeSource,
  spec: S,
): HistoryTexture<S> {
  const general: targets.PersistentSpec = spec;
  const both = targets.create(root, size, { odd: general, even: general });
  // TypeScript cannot resolve a target's conditional members for generic S
  const sides = targets.pair(both.odd, both.even) as unknown as targets.Pair<S>;
  let kept = false;
  let settled = false;
  let count = 0;
  const settle = (outcome: Outcome) => {
    if (outcome === 'submitted') return;
    sides.swap();
    count--;
    kept &&= settled;
  };
  const fit = () => {
    if (both.fit()) kept = false;
  };
  const destroy = () => both.destroy();

  return {
    now: sides.read,
    before: sides.write,

    get count() {
      return count;
    },

    fit,

    turn(target) {
      fit();
      settled = kept;
      sides.swap();
      count++;
      kept = true;
      onSettle(target, settle);
      return settled;
    },

    reset() {
      kept = false;
    },

    destroy,
    [Symbol.dispose]: destroy,
  };
}
