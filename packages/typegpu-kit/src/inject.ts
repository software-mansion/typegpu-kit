/**
 * Provides helpers for writing modules. `unfilled` reports a missing fill, `byStage` selects
 * storage buffer access for each shader stage, and `Checked` checks an options literal whose type
 * a factory infers.
 *
 * @module
 */

import {
  std,
  type Configurable,
  type d,
  type StorageFlag,
  type TgpuAccessor,
  type TgpuBuffer,
  type TgpuRoot,
} from 'typegpu';

/** Supplies the current resource when an operation reads `output`. */
export interface Produces<T> {
  readonly output: T;
}

/** Keeps an inferred input when its check returns `never`, or reports the check's error. */
export type Accept<T, E> = [E] extends [never] ? T : E;

/**
 * Fills module accessors for pipelines created from the configuration it is piped into. Modules
 * return it from `inject()`, as TypeGPU caches do. Use `root.pipe(table.inject())`.
 */
export type Inject = (cfg: Configurable) => Configurable;

/** Provides a module fill through `root.pipe(module.inject())`. */
export interface Injectable {
  inject(): Inject;
}

/** Fills shaders in a list of `fills`: a module, or a function such as `(cfg) => cfg.with(time, clock)`. */
export type Fill = Injectable | Inject;

/** Applies `fills` in order, so a later one overrides an earlier one. */
export const filling =
  (fills: readonly Fill[]): Inject =>
  (cfg) =>
    fills.reduce((next, fill) => next.pipe('inject' in fill ? fill.inject() : fill), cfg);

/**
 * Creates an accessor default that reports a missing `inject()` fill. A shader that reads it fails
 * to resolve with the module's name and the fill it needs. For example,
 * ``tgpu.accessor(d.arrayOf(d.u32), unfilled("a neighbour grid's cells", 'cells', 'the
 * `grid.create` it walks'))``.
 *
 * @param what what the accessor holds, as the error names it
 * @param instance what the caller calls the module, in `root.pipe(instance.inject())`
 * @param origin what made that module
 * @returns an accessor's default that throws when a shader reads it
 */
export const unfilled = (what: string, instance: string, origin: string) => (): never => {
  throw new Error(
    `The pipeline is missing a fill for ${what}. Create it from \`root.pipe(${instance}.inject())\`, where \`${instance}\` is ${origin}.`,
  );
};

/**
 * Fills a storage accessor with read-write access in compute shaders and read-only access in other
 * stages. WebGPU forbids read-write storage in vertex stages, and a dispatch cannot bind the same
 * buffer both ways. Selects access while the shader stage resolves.
 *
 * @param buffer a storage buffer
 * @returns a fill for an accessor of the buffer's schema
 */
export const byStage = <T extends d.AnyWgslData>(
  buffer: TgpuBuffer<T> & StorageFlag,
): TgpuAccessor.In<T> => {
  const readonly = buffer.as('readonly');
  const mutable = buffer.as('mutable');

  // TypeScript cannot resolve the conditional type In<T> for generic T
  return (() => (std.getShaderStage() === 'compute' ? mutable : readonly)) as TgpuAccessor.In<T>;
};

type KeysOf<U> = U extends unknown ? keyof U : never;

type PropOf<U, K extends PropertyKey> = U extends unknown
  ? K extends keyof U
    ? U[K]
    : never
  : never;

// Module handles, such as a camera given as an `eye`, a target or a `List`, are values, not options to check
type Known<T, S> = T extends
  | readonly unknown[]
  | ((...args: never) => unknown)
  | Disposable
  | { inject(...args: never[]): unknown }
  | { readonly output: unknown }
  | { readonly count: () => number; readonly slot: (i: number) => number }
  | { readonly resourceType: 'texture' | 'texture-view' | 'buffer' | 'sampler' }
  ? T
  : KnownOptions<T, S>;

type KnownOptions<T, S> = {
  readonly [K in keyof T]: K extends KeysOf<NonNullable<S>>
    ? Known<T[K], PropOf<NonNullable<S>, K>>
    : `${K & string} is not an option here`;
};

/**
 * Types an options parameter whose literal type `O` a factory infers, against the options type
 * `S`, so a mistake is an error at the literal and never changes the type of what the factory
 * returns. A value of the wrong type is reported against `S`, and a key `S` lacks is reported at
 * the key as the type `'<key> is not an option here'`, such as `'smapled is not an option here'`.
 */
export type Checked<O, S> = O extends S
  ? O extends KnownOptions<O, S>
    ? O
    : KnownOptions<O, S>
  : S;

/** @hidden */
export { checkDispatch } from './dispatchLimit.ts';

/** @hidden */
export function checkStorage(root: TgpuRoot, where: string, what: string, bytes: number) {
  const limits = root.device.limits;
  const limit =
    limits.maxBufferSize < limits.maxStorageBufferBindingSize
      ? 'maxBufferSize'
      : 'maxStorageBufferBindingSize';
  if (bytes <= limits[limit]) return;
  throw new RangeError(
    `${where}: storing ${what} takes ${bytes} bytes. The device limit \`${limit}\` is ${limits[limit]} bytes.`,
  );
}
