/**
 * Compiles code to read the previous frame's values, for motion vectors and reprojection.
 * `previously` compiles a function again with the previous values that `temporal` fills supply. A
 * table created with `history` keeps last frame's rows this way, and a camera its last view.
 *
 * @module
 */

import { isTgpuFn, tgpu, type TgpuFn, type TgpuGenericFn } from 'typegpu';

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
