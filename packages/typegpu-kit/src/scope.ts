/**
 * Makes a root that remembers what is made from it, so a scene or a part of one compiles and frees
 * it all in one call each. It is optional: every module keeps its own `initAsync` and `destroy`,
 * for a plain root and for freeing one early.
 *
 * @module
 * @flat
 */

import type { TgpuRoot, WithBinding } from 'typegpu';
import type { Inject } from './inject.ts';
import { freeEach } from './owned.ts';
import * as pipelines from './pipelines.ts';

/** What a scope frees beside what is made from it: anything with `destroy()`, or a function. */
export type Cleanup = (() => void) | { destroy(): void };

/** A root that owns what is made from it, for any function that takes a `TgpuRoot`. */
export interface Scope extends TgpuRoot, Disposable {
  /** Reports whether `destroy` has run. Making a buffer, texture or query set then throws. */
  readonly destroyed: boolean;
  /**
   * Compiles every pipeline made from this scope and the scopes inside it, including those made
   * while it compiles. Await it before the first frame, and again after making more.
   */
  compile(options?: pipelines.CompileOptions): Promise<void>;
  /**
   * Takes something made elsewhere, such as a listener's cleanup, to free at `destroy`, and returns
   * it. Frees it at once in a destroyed scope, as for a file that finished loading late.
   */
  add<T extends Cleanup>(item: T): T;
  /**
   * Uploads what the CPU wrote to every table made from this scope and the scopes inside it, but
   * those with `upload: 'manual'` or `history`. A loop made from the scope calls it before each submit.
   */
  flush(): void;
  /**
   * Frees every buffer, texture and query set made from this scope and the scopes inside it, and
   * what it was given, the last first. When one throws, frees the rest, then rethrows. Keeps the
   * device, and later calls do nothing.
   */
  destroy(): void;
}

interface Held {
  destroy(): void;
  readonly destroyed?: boolean;
}

interface Inside {
  readonly base: TgpuRoot;
  readonly held: Set<Held>;
  readonly warm: Set<pipelines.Warmable>;
  readonly uploads: Set<() => void>;
}

const insides = new WeakMap<object, Inside>();

/**
 * Tells the scope that `root` is what a module holds beside what it made from `root`: a request to
 * abort in `destroy`, or pipelines made at first use in `initAsync`. Does nothing for a plain root.
 *
 * @returns a function that takes it back, for the module's own `destroy`
 */
export function join(
  root: TgpuRoot,
  module: Partial<Held & pipelines.Warmable & { flush(): void }>,
): () => void {
  const inside = insides.get(root);
  const { initAsync, destroy, flush: upload } = module;
  const warming = initAsync && { initAsync };
  const held = destroy && { destroy };
  if (warming) inside?.warm.add(warming);
  if (held) inside?.held.add(held);
  if (upload) inside?.uploads.add(upload);
  return () => {
    if (warming) inside?.warm.delete(warming);
    if (held) inside?.held.delete(held);
    if (upload) inside?.uploads.delete(upload);
  };
}

/** Uploads what the CPU wrote to the tables of the scope that `root` is, or nothing for a plain root. */
export function flush(root: TgpuRoot): void {
  for (const upload of insides.get(root)?.uploads ?? []) upload();
}

/**
 * Makes a root that owns what is made from it. Pass it wherever a root goes. A scope made from a
 * scope ends with it, or earlier with its own `destroy`, so make one for each part that comes and
 * goes, such as a level.
 *
 * ```ts
 * const level = scope(root);
 * const enemies = instances.create(level, pool, { capacity: 64 });
 * const glow = bloom.create(level, { source: hdr });
 * await level.compile();
 * // when the level is over
 * level.destroy();
 * ```
 *
 * @param root the root or scope to make things from
 * @returns a root to make things from, compile and destroy
 */
export function scope(root: TgpuRoot): Scope {
  const outer = insides.get(root);
  const base = outer?.base ?? root;
  const held = new Set<Held>();
  const warm = new Set<pipelines.Warmable>();
  const uploads = new Set<() => void>();
  const uncompiled = new Set<pipelines.Warmable>();
  let destroyed = false;
  let sweepAt = 64;

  const own = <Args extends unknown[], T extends object>(make: (...args: Args) => T) => {
    return (...args: Args): T => {
      if (destroyed) throw new Error('The scope was destroyed. Make a new one from its root.');
      const made = make.apply(base, args) as T & (Held | { readonly buffer: Held });
      // Test for `destroy` first: a buffer's own `buffer` allocates it before its usage is set
      held.add('destroy' in made ? made : made.buffer);
      if (held.size >= sweepAt) {
        for (const old of held) if (old.destroyed) held.delete(old);
        sweepAt = Math.max(64, held.size * 2);
      }
      return made;
    };
  };
  const later = <Args extends unknown[], T extends pipelines.Warmable>(
    make: (...args: Args) => T,
  ) => {
    return (...args: Args): T => {
      const made = make(...args);
      uncompiled.add(made);
      return made;
    };
  };
  const configured = (from: WithBinding): WithBinding =>
    ({
      with: (slot: never, value: never) => configured(from.with(slot, value)),
      pipe: (fill: Inject) => configured(from.pipe(fill)),
      createComputePipeline: later(from.createComputePipeline.bind(from)),
      createRenderPipeline: later(from.createRenderPipeline.bind(from)),
      // oxlint-disable-next-line no-restricted-properties -- a scope forwards every method
      createGuardedComputePipeline: later(from.createGuardedComputePipeline.bind(from)),
    }) as unknown as WithBinding;

  const compile = async (start: pipelines.Compile, options?: pipelines.CompileOptions) => {
    const done = new Set<pipelines.Warmable>();
    let next = [...warm, ...uncompiled];
    // oxlint-disable-next-line no-unmodified-loop-condition -- the scope may end while it awaits
    while (next.length > 0 && !destroyed) {
      await start(next, options);
      // Forget them only now, so a call made meanwhile waits for them too
      for (const each of next) {
        done.add(each);
        uncompiled.delete(each);
      }
      next = [...warm, ...uncompiled].filter((each) => !done.has(each));
      // What the first round made late would report progress from 0 again
      const { onProgress: _, ...rest } = options ?? {};
      options = rest;
    }
  };
  const destroy = () => {
    if (destroyed) return;
    destroyed = true;
    leave();
    // A scope made from this one now makes from it, which throws
    insides.delete(self);
    const last = [...held].toReversed();
    held.clear();
    warm.clear();
    uploads.clear();
    uncompiled.clear();
    freeEach(last.map((each) => () => each.destroy()));
  };

  const added = {
    ...configured(base),
    createBuffer: own(base.createBuffer),
    createUniform: own(base.createUniform),
    createMutable: own(base.createMutable),
    createReadonly: own(base.createReadonly),
    createTexture: own(base.createTexture),
    createQuerySet: own(base.createQuerySet),
    get destroyed() {
      return destroyed;
    },
    compile: (options?: pipelines.CompileOptions) => compile(pipelines.compile, options),
    add<T extends Cleanup>(item: T): T {
      const free: Held = 'destroy' in item ? item : { destroy: item };
      if (destroyed) free.destroy();
      else held.add(free);
      return item;
    },
    flush: () => flush(self),
    destroy,
    [Symbol.dispose]: destroy,
  };
  // TypeGPU keeps state in private fields, so each method runs on the root it belongs to
  const bound = new Map<unknown, unknown>();
  const self = new Proxy(base, {
    get(_target, key) {
      if (key === '~unstable') return self;
      if (key in added) return added[key as keyof typeof added];
      const value = Reflect.get(base, key, base) as unknown;
      if (typeof value !== 'function') return value;
      if (!bound.has(value)) bound.set(value, value.bind(base));
      return bound.get(value);
    },
  }) as Scope;

  insides.set(self, { base, held, warm, uploads });
  const leave = join(root, {
    initAsync: (start = pipelines.compile) => compile(start),
    destroy,
    flush: () => flush(self),
  });
  return self;
}
