/**
 * Compiles code to read the previous frame's values, for motion vectors and reprojection.
 * `previously` compiles a function again with the previous values that `temporal` fills supply. A
 * table created with `history` keeps last frame's rows this way, and a camera its last view.
 * `texture` keeps the last picture for a pass that draws each frame from it.
 *
 * @module
 * @owns targets: the two textures of a `history.texture`
 * @allocates on resize: both textures
 * @records `turn` before the pass that draws a `history.texture`.
 */

import {
  isTgpuFn,
  tgpu,
  type TgpuCommandEncoder,
  type TgpuFn,
  type TgpuGenericFn,
  type TgpuRoot,
} from 'typegpu';
import { onSettle, type Frame, type Outcome } from './frames.ts';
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
export const temporal = <T, P = T>(current: T, previous: P): T | P =>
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
