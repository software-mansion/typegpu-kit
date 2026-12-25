/**
 * Runs sequences in time: generators that wait at `yield*` and go on in a later frame, such as a
 * door that opens after its switch or a level that ends and starts again.
 *
 * @module
 * @records `run(dt)` once a frame, with the seconds that passed in the game: `frame.dt`, less of
 * it in slow motion, or the steps a fixed step ran
 */

import { freeEach } from './owned.ts';

/** What a coroutine waits for: some seconds, or a function that returns true. */
export type Wait =
  | (() => boolean)
  | { readonly seconds: number; readonly each: ((t: number) => void) | undefined };

/**
 * What a `function*` that waits returns. Call one from another with `yield*`, which gives what it
 * returns.
 */
export type Routine<T = void> = Generator<Wait, T, number>;

const next = () => true;

/**
 * Waits until the next `run`.
 *
 * @returns the `dt` given to it, in seconds
 */
export function* nextFrame(): Routine<number> {
  return yield next;
}

/**
 * Waits until `run` has been given `duration` seconds in all. Waits that follow each other keep
 * time at any frame rate, since each starts where the one before it ended, not at its frame. 0
 * waits until the next `run`. Throws unless `duration` is finite and not negative.
 *
 * @param duration how long to wait, in seconds
 * @param each runs at each `run` until then with the share of the time passed, to 1 at the end, as
 * a tween does. Default none
 * @returns a wait to `yield*`
 */
export function* seconds(duration: number, each?: (t: number) => void): Routine {
  if (!(duration >= 0 && duration < Infinity)) {
    throw new RangeError(`seconds() takes a finite duration of 0 or more, got ${duration}.`);
  }
  yield { seconds: duration, each };
}

/**
 * Waits until `ready` returns true. It runs at each `run`, from the next one.
 *
 * @param ready what to test, such as `() => a.done && b.done`
 * @returns a wait to `yield*`
 */
export function* when(ready: () => boolean): Routine {
  yield ready;
}

/**
 * Waits for a promise, such as a readback's `next()`, and goes on at the first `run` after it
 * settles.
 *
 * @param promise the promise to wait for
 * @returns the promise's value, or throws its error
 */
export function* until<T>(promise: PromiseLike<T>): Routine<T> {
  let settled: { readonly value: T } | { readonly error: unknown } | undefined;
  promise.then(
    (value) => (settled = { value }),
    (error: unknown) => (settled = { error }),
  );
  yield () => settled !== undefined;
  if ('error' in settled!) throw settled.error;
  return settled!.value;
}

/** A coroutine that `start` runs. */
export interface Coroutine extends Disposable {
  /** Tells whether it has ended: it returned, threw or was cancelled. */
  readonly done: boolean;
  /**
   * Ends it where it waits, running its `finally` blocks and `using` disposals. A wait in one of
   * those ends it there. Also `[Symbol.dispose]`.
   */
  cancel(): void;
}

export interface Coroutines extends Disposable {
  /**
   * Starts a coroutine at the next `run`, or later in the current one when a coroutine starts it.
   * It runs beside the one that started it and outlives it, unless that one cancels it.
   */
  start(routine: Generator<Wait, unknown, number>): Coroutine;
  /**
   * Goes on with every coroutine whose wait is over, in the order they started. An error a
   * coroutine throws ends it and leaves `run`, as any error in a frame does.
   *
   * @param dt the seconds that passed since the last call
   */
  run(dt: number): void;
  /** Counts the coroutines that have not ended. */
  readonly size: number;
  /** Cancels every coroutine. Also `[Symbol.dispose]`. */
  destroy(): void;
}

/** Rounding that frame times summed up to a duration may lack, in seconds. */
const ROUNDING = 1e-6;

/**
 * Creates a scheduler for coroutines that go on when you call `run`.
 *
 * @returns a scheduler you start coroutines on and destroy
 */
export function create(): Coroutines {
  /** Runs a coroutine as far as `dt` seconds take it, and tells when it has ended. */
  const live = new Map<Coroutine, (dt: number) => void>();

  function start(routine: Generator<Wait, unknown, number>): Coroutine {
    let wait: Wait | undefined;
    /** The seconds since the wait began, some of them already when the one before it ended late. */
    let passed = 0;
    let done = false;
    let running = false;

    const over = (dt: number) => {
      if (!wait) return true;
      if (typeof wait === 'function') {
        passed = 0;
        return wait() && !done;
      }
      passed += dt;
      const ended = passed >= wait.seconds - ROUNDING;
      wait.each?.(ended ? 1 : passed / wait.seconds);
      if (ended) passed = wait.seconds > 0 ? Math.max(0, passed - wait.seconds) : 0;
      return ended && !done;
    };

    const close = () => {
      live.delete(coroutine);
      routine.return(undefined);
    };

    const advance = (dt: number) => {
      running = true;
      try {
        for (let left = dt; !done && over(left); left = 0) {
          const step = routine.next(dt);
          if (step.done) done = true;
          else wait = step.value;
          // Only a wait of some seconds can end in the frame it began, by the time left over
          if (typeof wait === 'function' || !wait?.seconds) break;
        }
      } catch (error) {
        done = true;
        throw error;
      } finally {
        running = false;
        if (done) close();
      }
    };

    const coroutine: Coroutine = {
      get done() {
        return done;
      },
      cancel() {
        if (done) return;
        done = true;
        // A running generator can't be closed, so `advance` closes it as it waits
        if (!running) close();
      },
      [Symbol.dispose]: () => coroutine.cancel(),
    };
    live.set(coroutine, advance);
    return coroutine;
  }

  const destroy = () => {
    freeEach([...live.keys()].map((each) => () => each.cancel()));
  };

  return {
    start,
    run(dt) {
      for (const advance of live.values()) advance(dt);
    },
    get size() {
      return live.size;
    },
    destroy,
    [Symbol.dispose]: destroy,
  };
}
