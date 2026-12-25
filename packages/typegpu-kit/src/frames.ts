import type { TgpuCommandEncoder, TgpuComputePass, TgpuRoot } from 'typegpu';
import { flush } from './scope.ts';
import type { SizeSource } from './targets.ts';

export { animate, type AnimateOptions, type Animation, type Schedule } from './animate.ts';

/** Says whether an encoder's commands were submitted or abandoned. */
export type Outcome = 'submitted' | 'discarded';

/** Records one tick. Use `identityOf` to recognise its views. */
export interface Frame {
  /** Read the encoder at each call. An early submit replaces it. */
  readonly encoder: TgpuCommandEncoder;
  /** Reports seconds since the first completed frame. */
  readonly time: number;
  /** Reports seconds since the previous completed frame, or zero on the first frame. */
  readonly dt: number;
  /** Counts frames completed before this one. */
  readonly index: number;
  /** Runs once when the tick completes, even if idle. Drops the callback on failure. */
  afterSubmit(callback: () => void): void;
  /** Reports the next batch's outcome. An idle batch reports `'discarded'`. */
  onSettle(callback: (outcome: Outcome) => void): void;
  /** Shares the tick and its encoder with a different, finite, nonnegative time step. */
  with(options: { dt: number }): Frame;
}

/** Lets the loop's recorder submit a batch before the tick ends. */
export interface LoopFrame extends Frame {
  with(options: { dt: number }): LoopFrame;
  /** End all passes first. The next read of `encoder` starts a fresh batch. */
  submit(): void;
}

export interface ManualFrames {
  /** Borrows one encoder until you settle this frame. Give finite, nondecreasing seconds. */
  begin(encoder: TgpuCommandEncoder, seconds: number): Frame;
  /** Pass the frame returned by `begin` once you submit or abandon its encoder. */
  settle(frame: Frame, outcome: Outcome): void;
}

export interface Frames extends Disposable {
  /**
   * Runs one tick. Only reading `encoder` creates an encoder to submit. Requires finite, nondecreasing
   * `seconds`. Throws for an invalid time, a nested frame or an asynchronous recorder. Returns
   * false if the loop is destroyed before or during recording. Runs all callbacks due. If
   * any throw, a submitted frame still counts. Rethrows the one error, or all in an `AggregateError`.
   */
  run(seconds: number): boolean;
  /**
   * Reports the `seconds` of the last completed frame, or undefined before the first. Another
   * animation on this loop continues from this time.
   */
  readonly seconds: number | undefined;
  /** Stops future submissions and keeps borrowed resources alive. Also `[Symbol.dispose]`. */
  destroy(): void;
}

/**
 * Reads the encoder of a frame at the call, or takes an encoder as it is, for a recording method
 * that accepts either.
 *
 * @param target a frame or an encoder
 * @returns the encoder to record into now
 */
export const encoderOf = (target: Frame | TgpuCommandEncoder): TgpuCommandEncoder =>
  'encoder' in target ? target.encoder : target;

/** Stands for no `dt`: long enough for any easing to arrive. */
const AT_ONCE = 1e9;

/**
 * Picks the seconds a recording method eases by: its `dt` option, else the frame's, else, with an
 * encoder alone, a step long enough for any easing to arrive.
 *
 * @param target a frame or an encoder
 * @param dt the method's `dt` option
 * @returns the seconds to ease by
 */
export const dtOf = (target: Frame | TgpuCommandEncoder, dt?: number): number =>
  dt ?? ('encoder' in target ? target.dt : AT_ONCE);

/**
 * Registers a batch callback. A bare encoder counts as submitted immediately.
 *
 * @param target the frame or encoder to observe
 * @param callback receives the outcome when the batch settles
 * @returns nothing
 */
export function onSettle(
  target: Frame | TgpuCommandEncoder,
  callback: (outcome: Outcome) => void,
): void {
  if ('onSettle' in target) target.onSettle(callback);
  else callback('submitted');
}

const whole = /* @__PURE__ */ Symbol('whole');

/**
 * Identifies views that belong to the same batch.
 *
 * @hidden
 * @param target a frame, a view of it or an encoder
 * @returns the original frame or the bare encoder unchanged
 */
export function identityOf(target: Frame | TgpuCommandEncoder): object {
  return (target as { [whole]?: Frame })[whole] ?? target;
}

function view<F extends Frame>(frame: F, dt: number): F {
  if (!Number.isFinite(dt) || dt < 0) {
    throw new RangeError(`Frame dt must be finite and nonnegative, got ${dt}.`);
  }
  return Object.create(frame, { dt: { value: dt }, [whole]: { value: frame } });
}

/** One frame, open until it settles. A loop's has its encoder, which a compute pass can't tell. */
interface Tick {
  open: boolean;
  encoder?: TgpuCommandEncoder | undefined;
}
let active: Tick | undefined;
const held = /* @__PURE__ */ new WeakMap<SizeSource, SizeSource & { readonly tick: Tick }>();

/**
 * Reads a size as a frame first read it until that frame settles, so that textures change between
 * frames. Each size remembers its frame, so other loops and hosts on the device don't end the hold.
 *
 * @hidden
 * @param source the size to read
 * @returns the size held, or `source` itself outside a frame
 */
export function steady(source: SizeSource): SizeSource {
  const kept = held.get(source);
  if (kept?.tick.open) return kept;
  if (!active?.open) return source;
  const { width, height, pixelRatio = 1 } = source;
  const read = { width, height, pixelRatio, tick: active };
  held.set(source, read);
  return read;
}

/**
 * Guards queue writes against changing data a pass in the same batch already reads.
 *
 * @hidden
 * @param message the error to throw on a conflicting write
 * @returns a function that tracks reads and rejects conflicting uploads
 */
export function uploadGuard(message: string) {
  const read = new WeakSet<object>();
  return (uploads: boolean, pass?: TgpuComputePass, encoder = active?.encoder) => {
    if (uploads && ((encoder && read.has(encoder)) || (pass && read.has(pass)))) {
      throw new Error(message);
    }
    if (pass) {
      read.add(pass);
      if (encoder) read.add(encoder);
    }
  };
}

function timeline() {
  let origin: number | undefined;
  let previous: number | undefined;
  let seconds = 0;
  let index = 0;
  let recording: Frame | undefined;
  let tick: Tick | undefined;
  let outer: Tick | undefined;
  const pending: (() => void)[] = [];
  const settling: ((outcome: Outcome) => void)[] = [];
  const errors: unknown[] = [];

  function check(frame: Frame) {
    if (!recording || recording !== frame) {
      throw new Error(
        'Frame closed or foreign. This can only be called while its frame is recording.',
      );
    }
  }

  function drain<A extends unknown[]>(callbacks: ((...args: A) => void)[], ...args: A) {
    for (const callback of callbacks) {
      try {
        callback(...args);
      } catch (error) {
        errors.push(error);
      }
    }
    callbacks.length = 0;
  }

  return {
    get seconds() {
      return previous;
    },
    errors,
    begin(now: number, encoder: () => TgpuCommandEncoder, next: Tick): Frame {
      if (!Number.isFinite(now) || (previous !== undefined && now < previous)) {
        throw new RangeError(`Frame time must be finite and nondecreasing, got ${now}.`);
      }
      seconds = now;
      const frame: Frame = {
        index,
        time: now - (origin ?? now),
        dt: now - (previous ?? now),
        get encoder() {
          check(frame);
          return encoder();
        },
        onSettle(callback) {
          check(frame);
          settling.push(callback);
        },
        afterSubmit(callback) {
          check(frame);
          pending.push(callback);
        },
        with({ dt }) {
          check(frame);
          return view(frame, dt);
        },
      };
      recording = frame;
      outer = active;
      active = tick = next;
      return frame;
    },
    check,
    settle(outcome: Outcome, resume?: Frame) {
      recording = undefined;
      drain(settling, outcome);
      recording = resume;
    },
    finish(completed: boolean) {
      recording = undefined;
      tick!.open = false;
      active = outer;
      if (completed) {
        origin ??= seconds;
        previous = seconds;
        index++;
        drain(pending);
      } else pending.length = 0;
    },
  };
}

/**
 * Tracks frames for a host that submits its own encoders.
 *
 * @returns a timeline you advance with `begin` and `settle`
 */
export function manual(): ManualFrames {
  const ticks = timeline();
  let busy = false;
  return {
    begin(encoder, seconds) {
      if (busy) throw new Error('Manual frames cannot overlap.');
      const frame = ticks.begin(seconds, () => encoder, { open: true });
      busy = true;
      return frame;
    },
    settle(frame, outcome) {
      ticks.check(frame);
      ticks.settle(outcome);
      ticks.finish(outcome === 'submitted');
      busy = false;
      if (ticks.errors.length) {
        const thrown = ticks.errors.splice(0);
        throw thrown.length === 1 ? thrown[0] : new AggregateError(thrown, 'A frame failed.');
      }
    },
  };
}

/**
 * Runs a synchronous recorder with a clock. Borrows the root and creates an encoder on demand.
 * Made from a scope, it uploads what the CPU wrote to the scope's tables before each submit.
 *
 * @submits always each encoder you use, at `frame.submit()` or when your recorder returns
 * @param record your frame, recorded into each frame's encoder
 * @returns a loop you `run` with each frame's time and destroy
 */
export function create(root: TgpuRoot, record: (frame: LoopFrame) => void): Frames {
  const ticks = timeline();
  let batch: Tick = { open: false };
  const encoder = () => (batch.encoder ??= root.createCommandEncoder());
  let running = false;
  let destroyed = false;
  const destroy = () => {
    destroyed = true;
  };

  function submit(resume?: Frame) {
    let outcome: Outcome = 'discarded';
    try {
      if (batch.encoder) {
        flush(root);
        batch.encoder.submit();
        outcome = 'submitted';
      }
    } finally {
      batch.encoder = undefined;
      ticks.settle(outcome, resume);
    }
  }

  return {
    run(seconds) {
      if (destroyed) return false;
      if (running) throw new Error('A frame cannot be recorded inside another frame.');
      batch = { open: true };
      const frame = ticks.begin(seconds, encoder, batch) as LoopFrame;
      frame.submit = () => {
        ticks.check(frame);
        if (!destroyed) submit(frame);
      };
      running = true;
      let finished = false;
      try {
        const result: unknown = record(frame);
        if (typeof (result as PromiseLike<unknown> | undefined)?.then === 'function') {
          throw new TypeError('Frame recorders must be synchronous; prepare async work first.');
        }
        if (!destroyed) {
          submit();
          finished = true;
        }
      } catch (error) {
        ticks.errors.unshift(error);
      }
      batch.encoder = undefined;
      if (!finished) ticks.settle('discarded');
      ticks.finish(finished);
      running = false;
      if (ticks.errors.length) {
        const thrown = ticks.errors.splice(0);
        throw thrown.length === 1 ? thrown[0] : new AggregateError(thrown, 'A frame failed.');
      }
      return finished;
    },
    get seconds() {
      return ticks.seconds;
    },
    destroy,
    [Symbol.dispose]: destroy,
  };
}
