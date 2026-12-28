/**
 * Provides shared hosting code without importing React Native. Includes runtime-owned values,
 * scene contracts, host options, `stage` to run a scene on a root and surface, and `watch` to
 * report device errors. The React Native `host` and `web.host` use it. The web and tests can
 * import it without react-native-worklets.
 *
 * @module
 * @kind platform
 * @owns a stage's frames and their animation, what its `attach` returned, and the scene and the
 * scope it was made from, which it destroys
 */

import type { TgpuRoot } from 'typegpu';
// Use named imports because worklets forwards them to the scene runtime. It does not forward
// namespace imports
import { animate, type Animation, type Schedule } from './animate.ts';
import { create as createFrames, type Frame, type Frames } from './frames.ts';
import { defined, emptyHolder, freeEach, owned, settles } from './owned.ts';
import { scope, type Cleanup, type Scope } from './scope.ts';
import type { Surface } from './targets.ts';

/**
 * Lists the features a host requests of every adapter that has them. Without the first, culled
 * instances draw everything.
 *
 * @hidden
 */
export const FEATURES: readonly GPUFeatureName[] = ['indirect-first-instance'];

/**
 * Defines a callback invoked where a value lives. On React Native, worklets run on the calling
 * runtime. Other functions run on the React Native JS thread with copied arguments. Elsewhere,
 * callbacks are plain functions.
 */
export type Callback<Args extends unknown[]> = (...args: Args) => void;

export interface OwnOptions {
  /**
   * Receives errors from `create`, sent closures and calls that worklets cannot schedule. An
   * uncaught error in a worklet otherwise aborts a release build. Default `console.error` on the
   * runtime that owns the value.
   * @cpu
   */
  readonly onError?: Callback<[unknown]>;
}

/** Keeps a value alive on one runtime and gives closures access to it there. */
export interface Owned<T> extends Disposable {
  /**
   * Runs `fn` with the value on its runtime, after earlier sent calls. Any runtime can call it, so
   * a gesture on the UI runtime can control a scene on a worker. Called from the value's own
   * runtime, it runs in a microtask in place without copying arguments. Across runtimes, worklets
   * copies `args` and caches objects by identity. If you change an object in place and send it
   * again, the runtime receives the first copy. Send a new object after a change. If `fn` returns
   * a promise, a rejection goes to `onError`.
   */
  send<Args extends unknown[]>(fn: (value: T, ...args: Args) => void, ...args: Args): void;
  /**
   * Runs `fn` from React Native or the page, as `send` does, and copies its result back as `post`
   * does. Awaits asynchronous functions on the runtime that owns the value. Rejects if `fn` throws
   * or its promise rejects, and once the value is destroyed.
   */
  run<R, Args extends unknown[]>(
    fn: (value: T, ...args: Args) => R,
    ...args: Args
  ): Promise<Awaited<R>>;
  /**
   * Calls `destroy` on the value's runtime after earlier sent calls, then releases the value
   * without waiting for their promises. A run still in flight meets destroyed resources. Drops
   * calls sent after it. Safe to call twice.
   */
  destroy(): void;
}

/**
 * Creates an owned value on the calling runtime, such as the JS thread, the web or a test.
 * Provides the same `Owned` interface as `runtimes.own` without worklets. Closures run in order in
 * microtasks.
 *
 * @param create makes the value, here
 * @returns a handle you send closures to and destroy
 */
export function local<T>(create: () => T | Promise<T>, options: OwnOptions = {}): Owned<T> {
  return owned(create, options.onError, {
    holder: { isHost: true, value: emptyHolder<T>() },
    runtime: undefined,
    schedule: (fn, ...args) => queueMicrotask(() => fn(...args)),
    back: (settle, value) => settle(value),
  });
}

/**
 * Defines the scene returned by `createScene`. A scene can return additional members for its
 * caller.
 */
export interface Scene {
  /**
   * Records the frame. Must be synchronous: the host submits when it returns, so it rejects a
   * `frame` that returns a promise as a scene error. Load and compile before, or in `ready`.
   */
  frame(frame: Frame): void;
  /**
   * Frees what the scene holds beside what it made from its root, which the host frees after it,
   * such as a worker. Default none.
   */
  destroy?(): void;
  /**
   * Resolves when the scene can draw, such as after compiling pipelines inside its frames. Keep
   * the loading screen visible until `stage.ready`. The host reports a rejection as a scene error.
   * Without this promise, the scene is ready at once. Default none.
   */
  readonly ready?: PromiseLike<unknown>;
}

/**
 * Makes a scene from a root the host frees with it, so a scene needs a `destroy` only for what it
 * holds beside the GPU, and compiles it all with `root.compile()`.
 */
export type CreateScene<Options, S extends Scene> = (
  root: Scope,
  surface: Surface,
  options: Options,
) => S | Promise<S>;

/**
 * Holds a scene's own options beside its host's. Required when `createScene` needs them.
 */
export type SceneOptions<Options> =
  Record<never, never> extends Options
    ? { readonly options?: Options }
    : { readonly options: Options };

/** Provides access to a hosted scene on the runtime where it runs. */
export interface Stage<S extends Scene, Canvas extends Surface = Surface> {
  /** Holds the scene the host created. */
  readonly scene: S;
  /** Holds the scope the scene was created on, which ends with it. */
  readonly root: Scope;
  /** Holds the canvas surface the scene draws into. */
  readonly surface: Canvas;
  /**
   * Holds the frame loop that records the scene. A `run` that throws reports the error as a
   * scene error, then rethrows it. After the first scene error, `run` returns false.
   */
  readonly loop: Frames;
  /**
   * Reports whether the scene's `ready` promise has resolved. True from the start if the scene has
   * no promise.
   */
  readonly ready: boolean;
}

/** Hosts a scene on a canvas with frames you can pause and resume. */
export interface Hosted<S extends Scene, Canvas extends Surface = Surface> extends Owned<
  Stage<S, Canvas>
> {
  /**
   * Stops frames and elapsed time for an app in the background, a canvas outside the viewport or a
   * pause menu. The first frame after `resume` has a `dt` of 0.
   */
  pause(): void;
  /** Resumes the frames after `pause`. */
  resume(): void;
}

/** A surface you can pause. `animate` runs no frames while it is paused. */
export type Pausing = Surface & { readonly paused: boolean; pause(): void; resume(): void };

/** Configures a canvas on the web or React Native. */
export interface CanvasOptions {
  /** Sets the canvas texture format. Default `navigator.gpu.getPreferredCanvasFormat()`. */
  readonly format?: GPUTextureFormat;
  /**
   * Controls canvas transparency. With `premultiplied`, alpha below 1 reveals what is behind the
   * canvas, and colours must be premultiplied by alpha. Default `opaque`.
   */
  readonly alphaMode?: GPUCanvasAlphaMode;
  /**
   * Sets the canvas texture usage flags. Use `RENDER_ATTACHMENT | COPY_SRC` for a loupe that
   * copies from the canvas. Default `GPUTextureUsage.RENDER_ATTACHMENT`.
   */
  readonly usage?: GPUTextureUsageFlags;
  /** Sets the colour space of canvas values. Default `'srgb'`. */
  readonly colorSpace?: PredefinedColorSpace;
  /**
   * Controls the range of canvas values for display. Use `{ mode: 'extended' }` with a float
   * `format`, such as `rgba16float`, to show values above 1 on an HDR screen. Default `{ mode:
   * 'standard' }`.
   */
  readonly toneMapping?: GPUCanvasToneMapping;
}

/**
 * Configures `web.host` and the React Native `host` beyond their canvas options. On React Native,
 * `schedule`, `maxRate`, `onFrame` and `attach` run on the scene runtime and must be worklets off
 * the JS thread; `onError` may be a plain function or a worklet.
 */
export interface HostOptions<
  S extends Scene,
  Canvas extends Surface = Surface,
> extends CanvasOptions {
  /**
   * Supplies a device that the host keeps alive. Tests can pass the device from a recording root.
   * React Native requires this or `root`. Default a device that the web host requests and destroys
   * with the scene.
   */
  readonly device?: GPUDevice;
  /**
   * Supplies a root that the host keeps alive, so scenes can share it. On React Native, requires
   * `on: 'js'`. Default a root that the host creates on `device` and destroys with the scene.
   */
  readonly root?: TgpuRoot;
  /**
   * Supplies animation frames. With false, call `stage.loop.run(seconds)` to draw on demand.
   * Default `requestAnimationFrame`, or the display's frames on React Native.
   */
  readonly schedule?: Schedule | false;
  /**
   * Returns the most frames to run per second, read at each refresh, as in `animate`. Default every
   * refresh.
   * @cpu
   */
  readonly maxRate?: () => number;
  /**
   * Runs after the scene's `frame` each frame, for page work such as a HUD that reads scene state.
   * An error stops the frames. Default none.
   * @cpu
   */
  readonly onFrame?: (stage: Stage<S, Canvas>, frame: Frame) => void;
  /**
   * Connects page code, such as orbit controls, to the stage after scene creation. The host frees
   * what it returns with the scene. Default none.
   * @cpu
   */
  readonly attach?: (stage: Stage<S, Canvas>) => Cleanup | void;
  /**
   * Starts the surface paused, so frames wait until `resume`. Default false.
   */
  readonly paused?: boolean;
  /**
   * Receives the first scene error, from `createScene`, a frame, `onFrame`, `ready` or the device,
   * which stops the frames. Also receives each error a sent closure throws, which leaves the
   * frames running. Default `console.error`.
   * @cpu
   */
  readonly onError?: Callback<[unknown]>;
  /**
   * Receives each uncaptured GPU error on a watched device and keeps the scene running, for an
   * optional effect whose failure should not stop it. A lost device still reaches `onError` and
   * stops the scene. On React Native, applies with `on: 'js'`, where the host watches the device.
   * Default none: the first uncaptured error stops it.
   * @cpu
   */
  readonly onUncaptured?: (error: Error) => void;
}

export interface StageOptions<S extends Scene, Canvas extends Surface = Surface> extends Pick<
  HostOptions<S, Canvas>,
  'schedule' | 'maxRate' | 'onFrame' | 'attach' | 'onUncaptured'
> {
  /**
   * Receives the first scene error once, after the frames stop: from a frame, `onFrame`, a
   * rejected `ready`, the watched device or `staged.fail`. `stage` rethrows what `createScene`
   * throws instead.
   * @cpu
   */
  readonly onError: (error: unknown) => void;
  /**
   * Watches the device from scene creation until `destroy`, and fails the stage on its first
   * uncaptured error or unexpected loss. Device events reach only the React Native JS thread, so
   * pass it there or on the web. Default none.
   */
  readonly watch?: GPUDevice;
  /**
   * Releases host resources, such as the surface and the root, at the end of `destroy`, also when
   * a cleanup throws. Does not run if `stage` throws. Default none.
   * @cpu
   */
  readonly release?: () => void;
}

/** Gives a host access to a stage and its lifecycle methods. */
export interface Staged<S extends Scene, Canvas extends Surface = Surface>
  extends Stage<S, Canvas>, Disposable {
  /** Pauses the surface and asks for no more animation frames. */
  pause(): void;
  /** Resumes the surface and its animation frames. */
  resume(): void;
  /**
   * Stops the frames and reports `error` to `onError`, unless the stage has failed or been
   * destroyed. Use it for errors the host finds itself, such as a validation error scope around a
   * frame.
   */
  fail(error: unknown): void;
  /**
   * Stops the frames, frees what `attach` returned, destroys the loop and the scene, then runs
   * `release`. When one of them throws, runs the rest, then rethrows the error, or an
   * `AggregateError` of all of them in order, with the first one's message. Also
   * `[Symbol.dispose]`.
   */
  destroy(): void;
}

/**
 * Creates a scene on the host's root and surface, then creates its frames and animation. Destroys
 * them in reverse order, with everything the scene made from the root it is given, a scope of
 * `root`. Owns the rule every host follows: the first error from a frame,
 * `onFrame`, `ready` or the watched device stops the frames and reaches `onError` once. A frame
 * you run yourself with `loop.run` also rethrows its error to you. If setup fails after scene
 * creation, destroys those resources and rethrows the error. The host keeps its root and surface
 * and destroys them in `release`.
 *
 * @param surface the surface the scene draws into, which the host keeps
 * @param createScene the scene file's `createScene`
 * @param hosting the scene's `options`, where frames come from, what takes their errors and what the
 * host runs beside
 * @returns the stage, which you destroy before the root and the surface
 */
export async function stage<Options, S extends Scene, Canvas extends Pausing>(
  root: TgpuRoot,
  surface: Canvas,
  createScene: CreateScene<Options, S>,
  hosting: StageOptions<S, Canvas> & SceneOptions<Options>,
): Promise<Staged<S, Canvas>> {
  const { schedule, maxRate, onError, onFrame, attach, release } = hosting;

  let animation: Animation | undefined;
  let status: 'running' | 'failed' | 'destroyed' = 'running';

  let scene: S | undefined;
  let frames: Frames | undefined;
  let detach: (() => void) | undefined;

  const fail = (error: unknown) => {
    if (status !== 'running') return;
    status = 'failed';
    animation?.destroy();
    frames?.destroy();
    onError(error);
  };

  const watching =
    hosting.watch && watch(hosting.watch, fail, defined({ onUncaptured: hosting.onUncaptured }));

  const its = scope(root);
  // Frees the animation, what `attach` returned, the loop, the scene, what it made, then the watch
  const cleanups = [
    () => animation?.destroy(),
    () => detach?.(),
    () => frames?.destroy(),
    () => scene?.destroy?.(),
    its.destroy,
    () => watching?.[Symbol.dispose](),
  ];

  const destroy = () => {
    if (status === 'destroyed') return;
    status = 'destroyed';
    freeEach(release ? [...cleanups, release] : cleanups);
  };

  try {
    const made = await createScene(its, surface, hosting.options ?? ({} as Options));
    scene = made;
    let ready = made.ready === undefined;

    // Call `frame` on the scene, so a class scene keeps its `this`. Return an async frame's
    // promise, which the frames reject before submitting
    const recorder = createFrames(its, (frame) => {
      const recorded: unknown = made.frame(frame);
      return settles(recorded) ? recorded : onFrame?.(staged, frame);
    });
    frames = recorder;
    // The watched device may have failed the stage while the scene was being created
    if (status !== 'running') recorder.destroy();

    // Scheduled and manual frames fail at the same boundary
    const loop: Frames = {
      run(seconds) {
        try {
          return recorder.run(seconds);
        } catch (error) {
          fail(error);
          throw error;
        }
      },
      get seconds() {
        return recorder.seconds;
      },
      destroy: recorder.destroy,
      [Symbol.dispose]: recorder.destroy,
    };

    const start = () => {
      if (schedule === false || status !== 'running') return;
      animation ??= animate(loop, { surface, onError: fail, ...defined({ schedule, maxRate }) });
    };

    const staged: Staged<S, Canvas> = {
      scene: made,
      root: its,
      surface,
      loop,

      get ready() {
        return ready;
      },

      pause() {
        surface.pause();
        animation?.destroy();
        animation = undefined;
      },

      resume() {
        surface.resume();
        start();
      },

      fail,
      destroy,
      [Symbol.dispose]: destroy,
    };

    detach = detachOf(attach?.(staged));
    start();

    made.ready?.then(() => {
      ready = true;
    }, fail);
    return staged;
  } catch (error) {
    status = 'destroyed';
    freeEach(cleanups, [error]);
  }
}

/** What differs between hosts: how each makes its root and its surface. */
export interface Mounting<Canvas extends Pausing> {
  /** A root that outlives the scene, or a function making one to destroy with it. */
  readonly root: TgpuRoot | (() => TgpuRoot | Promise<TgpuRoot>);
  /** Makes the canvas's surface, which the host destroys with the scene. */
  readonly surface: (root: TgpuRoot) => Canvas & Disposable;
  /** Watches the root's device, on the one thread its events reach. */
  readonly watched: boolean;
  /** Frees the worker the host made, before the surface and the root. Default none. */
  readonly release?: () => void;
}

/**
 * Makes a root and a surface and runs `stage` on them, as every host does on the runtime where its
 * scene lives. Frees both after the scene, or at once if any step throws.
 *
 * @param createScene the scene file's `createScene`
 * @param hosting the scene's `options` and what `stage` takes
 * @param mounting how this host makes its root and surface
 * @returns the stage, whose `destroy` frees everything `mount` made
 */
export async function mount<Options, S extends Scene, Canvas extends Pausing>(
  createScene: CreateScene<Options, S>,
  hosting: StageOptions<S, Canvas> & SceneOptions<Options>,
  mounting: Mounting<Canvas>,
): Promise<Staged<S, Canvas>> {
  const { root: given } = mounting;
  let root: TgpuRoot | undefined;
  let surface: (Canvas & Disposable) | undefined;

  const release = () =>
    freeEach([
      () => mounting.release?.(),
      () => surface?.[Symbol.dispose](),
      () => {
        if (root !== given) root?.destroy();
      },
    ]);

  try {
    root = typeof given === 'function' ? await given() : given;
    surface = mounting.surface(root);
    const staged = await stage(root, surface, createScene, {
      ...hosting,
      ...defined({ watch: mounting.watched ? root.device : undefined }),
      release,
    });
    if (surface.paused) staged.pause();
    return staged;
  } catch (error) {
    freeEach([release], [error]);
  }
}

function detachOf(held: Cleanup | void): (() => void) | undefined {
  if (held === undefined) return undefined;
  if (typeof held === 'function') return held;
  if (held !== null && typeof held === 'object' && typeof held.destroy === 'function') {
    return () => held.destroy();
  }
  throw new Error('`attach` must return a cleanup function or an object with `destroy()`.');
}

export interface WatchOptions {
  /**
   * Receives each uncaptured error and keeps the watch listening, so `onError` takes only an
   * unexpected loss. Default none: the first uncaptured error goes to `onError`.
   * @cpu
   */
  readonly onUncaptured?: (error: Error) => void;
}

/**
 * Reports the device's first uncaptured error or unexpected loss until disposed. Ignores
 * deliberate device destruction. WebGPU does not identify which scene caused an uncaptured error,
 * so every watcher of the device receives it. On React Native, these events reach only the JS
 * thread.
 *
 * @param device the device it listens to
 * @param onError takes the first error, once
 * @returns a watch you dispose to stop listening
 */
export function watch(
  device: GPUDevice,
  onError: (error: Error) => void,
  options: WatchOptions = {},
): Disposable {
  let listener: typeof onError | undefined = onError;
  const { onUncaptured } = options;

  // The device's lost promise and native event listener can outlive the watch
  const release = () => {
    listener = undefined;
    device.removeEventListener('uncapturederror', uncaptured);
  };

  const report = (error: Error) => {
    const notify = listener;
    release();
    notify?.(error);
  };

  const uncaptured = (event: Event) => {
    const error = new Error((event as GPUUncapturedErrorEvent).error.message);
    if (onUncaptured) onUncaptured(error);
    else report(error);
  };

  device.addEventListener('uncapturederror', uncaptured);
  void device.lost.then((info) => {
    if (info.reason !== 'destroyed') report(new Error(`The GPU device was lost: ${info.message}`));
  });

  return { [Symbol.dispose]: release };
}
