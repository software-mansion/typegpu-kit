/**
 * Hosts scenes on web canvases and provides surfaces, GPU pacing, pointer and key input
 * and orbit controls.
 *
 * @module
 * @kind platform
 * @platform web
 * @allocates each frame: a view of the canvas's texture, which is new every frame; under `paced`,
 * a promise of the frame's work; for `video`, an imported texture per read of a frame
 * @owns the canvas's configuration and a resize observer; a hosted scene also owns the surface, its
 * root and the device unless it was given them, the scene's stage and what its `attach` returned
 */

import { tgpu, type TgpuRoot } from 'typegpu';
import type { Schedule } from './animate.ts';
import {
  pan as panBy,
  turn as turnBy,
  zoom as zoomBy,
  type Orbit,
  type ZoomOptions,
} from './cameras.ts';
import { checkSize, configuration } from './canvases.ts';
import type { Frame } from './frames.ts';
import type * as videos from './video.ts';
import {
  FEATURES,
  local,
  mount,
  type CanvasOptions,
  type CreateScene,
  type Hosted as AnyHosted,
  type HostOptions as AnyHostOptions,
  type Scene,
  type SceneOptions,
  type Stage as AnyStage,
} from './hosting.ts';
import { asError } from './owned.ts';
import { join } from './scope.ts';
import type { ColorFormat, FixedSize, Surface as Base } from './targets.ts';

export type { CreateScene, Scene } from './hosting.ts';
export type { FixedSize } from './targets.ts';

export interface SurfaceOptions extends CanvasOptions {
  /**
   * Fixes the drawing-buffer size before `surface` returns. The canvas CSS size still scales it on screen. Default the layout size multiplied by
   * the capped pixel ratio, following layout changes.
   */
  readonly size?: FixedSize;
  /** Caps drawing-buffer pixels per CSS pixel unless `size` is set. Default 2. */
  readonly maxPixelRatio?: number;
  /** Starts the surface paused, so `animate` skips frames until `resume`. Default false. */
  readonly paused?: boolean;
}

export interface Surface extends Base {
  /**
   * Provides the canvas context for a TypeGPU colour attachment `view`. Only `view()` applies
   * pending size changes.
   */
  readonly context: GPUCanvasContext;
  /**
   * Reports the drawing-buffer size in pixels, from the fixed size or the layout size in device
   * pixels. Reports changes before the next `view()` applies them to the canvas.
   */
  readonly width: number;
  /** Reports the drawing-buffer height in pixels, as `width` does. */
  readonly height: number;
  /**
   * Reports the fixed size's pixel ratio, or follows zoom and screen changes when the size follows
   * layout.
   */
  readonly pixelRatio: number;
  /**
   * Reports whether the surface is paused, true between `pause` and `resume`. `animate` skips
   * frames while true.
   */
  readonly paused: boolean;
  /**
   * Fixes the drawing-buffer size from the next `view()`, as `options.size` does. Pass `undefined`
   * to follow layout changes.
   */
  setSize(size: FixedSize | undefined): void;
  /**
   * Caps drawing-buffer pixels per CSS pixel, as `options.maxPixelRatio` does, and sizes the
   * buffer again from the next `view()`. Pass `undefined` for the default 2.
   */
  setMaxPixelRatio(ratio: number | undefined): void;
  /**
   * Pauses the surface for a canvas outside the viewport or a pause menu. Hidden tabs need no
   * call, because browsers stop their animation frames.
   */
  pause(): void;
  /** Resumes the frames after `pause`. */
  resume(): void;
  /**
   * Returns a view of the current canvas texture, created once per texture. Applies pending size
   * changes first, which a pass using `context` would skip.
   */
  view(frame: Frame): GPUTextureView;
}

// A canvas has one context, which every surface on it shares. Only the surface that configured it
// last may unconfigure it, so a host released late, such as one destroyed while its scene loaded,
// leaves the context to its replacement
const configured = new WeakMap<HTMLCanvasElement, () => void>();

/**
 * Configures a canvas for the root. Matches its drawing buffer to the layout size or the fixed
 * `options.size`. Throws if the fixed size is invalid.
 *
 * @param canvas the canvas it configures and sizes
 * @returns a surface you draw into and destroy
 */
export function surface(
  root: TgpuRoot,
  canvas: HTMLCanvasElement,
  options: SurfaceOptions = {},
): Surface {
  let maxRatio = checkRatio(options.maxPixelRatio ?? 2);
  const format = (options.format ?? navigator.gpu.getPreferredCanvasFormat()) as ColorFormat;

  const maxSize = root.device.limits.maxTextureDimension2D;
  const clamp = (size: number) => Math.max(1, Math.min(maxSize, Math.round(size)));

  const layout = {
    width: canvas.width,
    height: canvas.height,
    pixelRatio: Math.min(window.devicePixelRatio || 1, maxRatio),
  };
  let fixed: Required<FixedSize> | undefined;
  let measured:
    | {
        readonly width: number;
        readonly height: number;
        readonly device: boolean;
        readonly ratio: number;
      }
    | undefined;

  const fix = (next: FixedSize | undefined) => {
    fixed = next && checkSize(next, maxSize, 'web.surface');
  };

  const size = () => fixed ?? layout;

  const refit = () => {
    if (!measured) {
      layout.pixelRatio = Math.min(window.devicePixelRatio || 1, maxRatio);
      return;
    }
    const { width, height, device, ratio } = measured;
    const scale = device ? Math.min(1, maxRatio / ratio) : Math.min(ratio, maxRatio);
    layout.width = clamp(width * scale);
    layout.height = clamp(height * scale);
    layout.pixelRatio = Math.min(ratio, maxRatio);
  };

  // Resizing clears the drawing buffer. The observer runs after drawing, so apply size changes
  // when the next frame acquires its texture
  const commit = () => {
    const { width, height } = size();
    if (canvas.width !== width) canvas.width = width;
    if (canvas.height !== height) canvas.height = height;
  };

  fix(options.size);
  const context = root.configureContext({ canvas, format, ...configuration(options) });

  const bounds = canvas.getBoundingClientRect();
  if (bounds.width > 0 && bounds.height > 0) {
    measured = {
      width: bounds.width,
      height: bounds.height,
      device: false,
      ratio: window.devicePixelRatio || 1,
    };
    refit();
  }
  commit();

  const observer = new ResizeObserver(([entry]) => {
    if (!entry) return;
    const ratio = window.devicePixelRatio || 1;
    const devicePixels = entry.devicePixelContentBoxSize?.[0];

    if (devicePixels) {
      measured = {
        width: devicePixels.inlineSize,
        height: devicePixels.blockSize,
        device: true,
        ratio,
      };
      refit();
      return;
    }

    const css = entry.contentBoxSize[0];
    if (!css) return;
    measured = { width: css.inlineSize, height: css.blockSize, device: false, ratio };
    refit();
  });

  // On WebKit, pixel-ratio changes require a layout change to update the drawing-buffer size
  try {
    observer.observe(canvas, { box: 'device-pixel-content-box' });
  } catch {
    observer.observe(canvas);
  }

  let texture: GPUTexture | undefined;
  let current: GPUTextureView | undefined;
  const view = () => {
    commit();

    const next = context.getCurrentTexture();
    if (next !== texture) {
      texture = next;
      current = next.createView();
    }
    return current!;
  };

  let paused = options.paused ?? false;
  const destroy = () => {
    leave();
    observer.disconnect();
    if (configured.get(canvas) !== destroy) return;
    configured.delete(canvas);
    context.unconfigure();
  };
  configured.set(canvas, destroy);
  const leave = join(root, { destroy });

  return {
    context,
    format,

    get width() {
      return size().width;
    },

    get height() {
      return size().height;
    },

    get pixelRatio() {
      return size().pixelRatio;
    },

    get paused() {
      return paused;
    },

    pause() {
      paused = true;
    },

    resume() {
      paused = false;
    },

    setSize: fix,

    setMaxPixelRatio(next) {
      maxRatio = checkRatio(next ?? 2);
      refit();
    },

    view,
    destroy,
    [Symbol.dispose]: destroy,
  };
}

function checkRatio(value: number): number {
  if (!Number.isFinite(value) || value <= 0) {
    throw new RangeError(
      `web.surface requires maxPixelRatio to be a finite number above 0, got ${value}.`,
    );
  }
  return value;
}

export interface PacedOptions {
  /**
   * Limits the number of frames whose GPU work may be unfinished when the next frame starts. Must
   * be an integer above 0. Default 2.
   */
  readonly inFlight?: number;
}

/**
 * Supplies animation frames that wait while `inFlight` frames remain unfinished on the GPU. Use as
 * `animate`'s `schedule` when frame callbacks can outpace GPU work. Throws unless `inFlight` is an
 * integer above 0.
 *
 * @param queue the device's queue, `root.device.queue`
 * @returns a schedule to give `animate`
 */
export function paced(
  queue: Pick<GPUQueue, 'onSubmittedWorkDone'>,
  options: PacedOptions = {},
): Schedule {
  const { inFlight = 2 } = options;
  if (!Number.isInteger(inFlight) || inFlight < 1) {
    throw new Error(
      `web.paced requires inFlight to be an integer above 0 frames, got ${inFlight}.`,
    );
  }

  // GPU work completes in order, so check frame fences oldest first
  const fences: Promise<unknown>[] = [];
  const requests = new Map<number, number | undefined>();
  let next = 0;

  return {
    request(callback) {
      // Request the fence after submission so it includes this frame's work
      fences.push(queue.onSubmittedWorkDone().catch(() => undefined));
      if (fences.length > inFlight) fences.shift();

      const id = ++next;
      requests.set(id, undefined);
      const start = () => {
        if (!requests.has(id)) return;
        const frame = requestAnimationFrame((milliseconds) => {
          requests.delete(id);
          callback(milliseconds);
        });
        requests.set(id, frame);
      };

      if (fences.length === inFlight) void fences[0].then(start);
      else start();
      return id;
    },

    cancel(id) {
      const frame = requests.get(id);
      if (frame !== undefined) cancelAnimationFrame(frame);
      requests.delete(id);
    },
  };
}

/** Provides the goal written by orbit controls, as in `cameras.orbit`. */
export interface OrbitGoal {
  yaw: number;
  pitch: number;
  distance: number;
  /** Sets the orbit target that `pan` moves. */
  target?: [number, number, number];
  /** Sets the vertical field of view, in radians, which `pan` moves by. */
  fov?: number;
}

export interface OrbitControlsOptions {
  /** Sets rotation per dragged pixel, in radians. Default 0.008, as `cameras.turn`. */
  readonly sensitivity?: number;
  /**
   * Sets wheel zoom speed. Each wheel step multiplies distance by e^(deltaY × zoomSpeed). At the
   * default, a trackpad's pinch zooms as far as the fingers move. Default 0.001.
   */
  readonly zoomSpeed?: number;
  /**
   * Orbits with this mouse button. `'secondary'` and `'middle'` leave the primary button and one
   * finger to other listeners, such as strokes that paint, and two fingers orbit by the move of
   * their midpoint. Default `'primary'`.
   */
  readonly button?: 'primary' | 'secondary' | 'middle';
  /**
   * Enables panning with the secondary button, or the middle one when the secondary orbits, and
   * with two fingers moving together, and zooms towards the pointer or the fingers. Moves `target`
   * as `cameras.pan` and `cameras.zoom` do, with the element's height. Requires the goal to have a
   * `target` and a `fov`. Default false.
   */
  readonly pan?: boolean;
  /**
   * Allows page scrolling around an embedded view. Vertical swipes and the wheel scroll the page.
   * Horizontal drags rotate the view. Pinches and the wheel with Ctrl or Command held zoom it. A
   * trackpad pinch sends that wheel modifier. With `pointer`, it decides only the wheel. Default
   * false, so the element handles every drag and wheel input.
   */
  readonly page?: boolean;
  /**
   * Leaves the element's `touch-action` and pointer capture to this pointer on the same element,
   * which sets them from its own `page`. Destroy the controls before the pointer. Default none, so
   * the controls set both.
   */
  readonly pointer?: Pointer;
  /**
   * Runs after each input that changes the goal, for views that draw on demand. Default none.
   * @cpu
   */
  readonly onChange?: () => void;
}

export interface OrbitControls extends Disposable {
  /**
   * Leaves the goal as it is while true, such as while the same drag moves an object. Starts false.
   */
  paused: boolean;
  /**
   * Removes the listeners and restores the element's `touch-action`, unless a pointer set it. Also
   * `[Symbol.dispose]`.
   */
  destroy(): void;
}

/** `PointerEvent.buttons` for each button. */
const BUTTONS = { primary: 1, secondary: 2, middle: 4 } as const;

/**
 * Connects pointer input to an orbit camera's goal. Drag to orbit and use the wheel or pinch to
 * zoom. With `pan`, drag the other button to move the target, and zoom towards the pointer. `update`
 * eases the camera towards the goal. Throws if `pan` is enabled but the goal has no target or fov.
 *
 * @param orbit an orbit camera, whose goal it writes
 * @param element what takes the drag, the wheel and the pinch
 * @returns the controls, which you destroy to remove the listeners
 */
export function orbitControls(
  orbit: { readonly goal: OrbitGoal; readonly distanceRange?: readonly [number, number] },
  element: HTMLElement,
  options: OrbitControlsOptions = {},
): OrbitControls {
  const { sensitivity, zoomSpeed = 0.001, button = 'primary', pan = false } = options;
  const { page = false, onChange } = options;
  const borrowed = options.pointer !== undefined;
  const { goal, distanceRange = [0, Infinity] } = orbit;
  if (pan && !(goal.target && goal.fov)) {
    throw new Error('web.orbitControls requires goal.target and goal.fov when pan is enabled.');
  }
  const turning = BUTTONS[button];
  const panning = button === 'secondary' ? BUTTONS.middle : BUTTONS.secondary;

  const turn = (dx: number, dy: number) => turnBy(goal, dx, dy, { sensitivity });

  const height = () => Math.max(1, element.clientHeight);
  const shift = (dx: number, dy: number) => panBy(goal as Orbit, dx, dy, { height: height() });

  /** Zooms, with `pan` towards the point at `x` and `y` on the page. */
  const zoom = (by: number, x: number, y: number) => {
    if (controls.paused) return;
    let at: ZoomOptions | undefined;
    if (pan) {
      const box = element.getBoundingClientRect();
      const [dx, dy] = [x - box.left - box.width / 2, y - box.top - box.height / 2];
      at = { dx, dy, height: height() };
    }
    zoomBy({ goal: goal as Orbit, distanceRange }, by, at);
    onChange?.();
  };

  const fingers = pinching((by, dx, dy, x, y) => {
    if (controls.paused) return;
    if (pan) shift(dx, dy);
    else if (button !== 'primary') turn(dx, dy);
    zoom(by, x, y);
  });

  const press = (event: PointerEvent) => {
    if (!borrowed) element.setPointerCapture(event.pointerId);
    fingers.down(event);
  };

  const drag = (event: PointerEvent) => {
    if (fingers.move(event) || fingers.count > 2 || controls.paused) return;

    const { x, y } = fingers.moved;
    if (pan && event.buttons === panning) {
      shift(x, y);
    } else if (event.buttons === turning) {
      turn(x, y);
    } else {
      return;
    }
    onChange?.();
  };

  // Touch drags otherwise scroll the page and cancel the pointer. In page mode, keep vertical
  // scrolling enabled
  const touchAction = element.style.touchAction;
  if (!borrowed) element.style.touchAction = page ? 'pan-y' : 'none';

  const listening = new AbortController();
  const { signal } = listening;
  element.addEventListener('pointerdown', press, { signal });
  element.addEventListener('pointermove', drag, { signal });
  element.addEventListener('pointerup', fingers.up, { signal });
  element.addEventListener('pointercancel', fingers.up, { signal });
  element.addEventListener('lostpointercapture', fingers.up, { signal });
  element.addEventListener('wheel', zoomer(page, zoomSpeed, zoom), { passive: false, signal });
  if (pan || button === 'secondary') element.addEventListener('contextmenu', menu, { signal });
  if (turning === BUTTONS.middle || (pan && panning === BUTTONS.middle)) {
    element.addEventListener('mousedown', still, { signal });
  }

  const destroy = () => {
    if (!borrowed) element.style.touchAction = touchAction;
    listening.abort();
  };

  const controls: OrbitControls = { paused: false, destroy, [Symbol.dispose]: destroy };
  return controls;
}

function menu(event: Event) {
  event.preventDefault();
}

// A middle press starts the browser's autoscroll as the default action of `mousedown`
function still(event: MouseEvent) {
  if (event.button === 1) event.preventDefault();
}

/**
 * Follows the pointers down on an element and reports each move of a pair as a pinch: the ratio of
 * their last spread to the new one, above 1 as they close, the move of their midpoint in CSS
 * pixels and where it is on the page. `move` returns whether the pair moved and leaves the event's
 * own move in `moved`.
 */
function pinching(on: (by: number, dx: number, dy: number, x: number, y: number) => void) {
  const pointers = new Map<number, { x: number; y: number }>();
  const middle = { x: 0, y: 0 };
  const moved = { x: 0, y: 0 };
  let spread = 0;

  const measure = () => {
    const [a, b] = pointers.values();
    middle.x = (a!.x + b!.x) / 2;
    middle.y = (a!.y + b!.y) / 2;
    return Math.hypot(a!.x - b!.x, a!.y - b!.y);
  };

  return {
    get count() {
      return pointers.size;
    },

    moved,

    down(event: PointerEvent) {
      pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
      if (pointers.size === 2) spread = measure();
    },

    move(event: PointerEvent): boolean {
      const held = pointers.get(event.pointerId);
      const { clientX, clientY } = event;
      // WebKit and Firefox on Android report no movementX/Y for touch, so follow the client position
      if (!held || !Number.isFinite(clientX) || !Number.isFinite(clientY)) {
        moved.x = event.movementX;
        moved.y = event.movementY;
        return false;
      }
      moved.x = clientX - held.x;
      moved.y = clientY - held.y;
      held.x = clientX;
      held.y = clientY;
      if (pointers.size !== 2) return false;
      const { x, y } = middle;
      const next = measure();
      const by = spread > 0 && next > 0 ? spread / next : 1;
      on(by, middle.x - x, middle.y - y, middle.x, middle.y);
      spread = next;
      return true;
    },

    up(event: PointerEvent) {
      pointers.delete(event.pointerId);
      if (pointers.size === 2) spread = measure();
    },
  };
}

/**
 * Every browser sends a trackpad's pinch as a wheel event with Ctrl held and a `deltaY` of 100
 * times the log of the fingers' ratio, so this many times the wheel's speed follows the fingers.
 */
const PINCH = { faster: 10, most: 30 };

/**
 * A wheel listener that zooms by e^(deltaY × `speed`), and by a trackpad's pinch as far as the
 * fingers move. With `page`, it leaves the wheel to the page unless Ctrl or Command is held.
 */
function zoomer(page: boolean, speed: number, zoom: (by: number, x: number, y: number) => void) {
  return (event: WheelEvent) => {
    if (page && !event.ctrlKey && !event.metaKey) return;
    event.preventDefault();
    // A mouse wheel turned with Ctrl held sends about 100 a notch, far more than a pinch
    const { deltaY } = event;
    const pinched = Math.max(-PINCH.most, Math.min(PINCH.most, deltaY)) * PINCH.faster;
    zoom(Math.exp((event.ctrlKey ? pinched : deltaY) * speed), event.clientX, event.clientY);
  };
}

/**
 * Runs with a pointer's position on the element: `x` and `y` from 0 to 1 across it with +y down,
 * as `rayAt` takes them and `projectAt` writes them.
 */
export type PointerHandler = (x: number, y: number, event: PointerEvent) => void;

export interface PointerOptions {
  /**
   * Runs as the pointer moves over the element, or anywhere while it holds a button down. Default
   * none.
   * @cpu
   */
  readonly move?: PointerHandler;
  /**
   * Runs as a button goes down on the element. Read the button from `event.button`. Default none.
   * @cpu
   */
  readonly down?: PointerHandler;
  /** Runs as a button comes up, or as the browser cancels the pointer. Default none. @cpu */
  readonly up?: PointerHandler;
  /** Runs as the pointer leaves the element with no button down. Default none. @cpu */
  readonly leave?: () => void;
  /**
   * Runs as the wheel turns or two fingers pinch on the element, with the factor to scale a
   * distance by, above 1 farther: e^(deltaY × 0.001) for the wheel, and the ratio of the fingers'
   * last spread to the new one for a pinch, on a trackpad too. Default none.
   * @cpu
   */
  readonly zoom?: (by: number) => void;
  /**
   * Allows page scrolling around an embedded element: touch drags scroll the page instead of
   * reaching `move`, and only the wheel with Ctrl or Command held zooms. Default false, so the
   * element takes every touch drag and wheel turn.
   */
  readonly page?: boolean;
  /** Shows the context menu on a secondary click. Default true. Set false to drag with it. */
  readonly menu?: boolean;
}

export interface Pointer extends Disposable {
  /** Holds the last position from 0 to 1 across the element, +y down. Starts at 0.5. */
  readonly x: number;
  /** Holds the last position from 0 to 1 down the element, as `x` does. */
  readonly y: number;
  /**
   * Tells whether the pointer is over the element or holds a button down that began on it. A
   * finger is over only while it touches.
   */
  readonly over: boolean;
  /** Holds the buttons held down, as `PointerEvent.buttons`: 1 primary, 2 secondary, 4 middle. */
  readonly buttons: number;
  /** Removes the listeners and restores the element's `touch-action`. Also `[Symbol.dispose]`. */
  destroy(): void;
}

/**
 * Follows the mouse, touch or pen on an element in the coordinates `rayAt` takes, 0 to 1 across
 * the element with +y down. Read the position each frame or take each move, press, release and
 * zoom. A button pressed on the element keeps the pointer until it comes up, so a drag continues
 * outside and its positions run past 0 and 1.
 *
 * @param element what the pointer moves over, usually the canvas
 * @returns the pointer, which you destroy to remove the listeners
 */
export function pointer(element: HTMLElement, options: PointerOptions = {}): Pointer {
  const { page = false, menu: menus = true, zoom } = options;
  const state = { x: 0.5, y: 0.5, over: false, buttons: 0 };
  const fingers = zoom && pinching((by) => zoom(by));
  const wheel = zoom && zoomer(page, 0.001, (by) => zoom(by));

  const follow = (event: PointerEvent) => {
    const box = element.getBoundingClientRect();
    state.x = (event.clientX - box.left) / Math.max(1, box.width);
    state.y = (event.clientY - box.top) / Math.max(1, box.height);
    state.buttons = event.buttons;
  };

  const move = (event: PointerEvent) => {
    follow(event);
    state.over = true;
    fingers?.move(event);
    options.move?.(state.x, state.y, event);
  };
  const down = (event: PointerEvent) => {
    element.setPointerCapture(event.pointerId);
    follow(event);
    state.over = true;
    fingers?.down(event);
    options.down?.(state.x, state.y, event);
  };
  const up = (event: PointerEvent) => {
    follow(event);
    fingers?.up(event);
    options.up?.(state.x, state.y, event);
  };
  const leave = (event: PointerEvent) => {
    // A captured pointer leaves only once its button is up
    if (event.buttons !== 0) return;
    state.over = false;
    state.buttons = 0;
    options.leave?.();
  };

  const touchAction = element.style.touchAction;
  element.style.touchAction = page ? 'pan-y' : 'none';

  const listening = new AbortController();
  const { signal } = listening;
  element.addEventListener('pointermove', move, { signal });
  element.addEventListener('pointerdown', down, { signal });
  element.addEventListener('pointerup', up, { signal });
  element.addEventListener('pointercancel', up, { signal });
  element.addEventListener('pointerleave', leave, { signal });
  if (fingers) element.addEventListener('lostpointercapture', fingers.up, { signal });
  if (wheel) element.addEventListener('wheel', wheel, { passive: false, signal });
  if (!menus) element.addEventListener('contextmenu', menu, { signal });

  const destroy = () => {
    element.style.touchAction = touchAction;
    listening.abort();
  };

  return {
    get x() {
      return state.x;
    },
    get y() {
      return state.y;
    },
    get over() {
      return state.over;
    },
    get buttons() {
      return state.buttons;
    },
    destroy,
    [Symbol.dispose]: destroy,
  };
}

export interface KeysOptions<Name extends string> {
  /** Supplies what hears the keys, such as a canvas with a `tabindex`. Default the window. */
  readonly target?: HTMLElement | Window;
  /**
   * Runs as the first key of a name goes down, and again as the keyboard repeats it, when
   * `event.repeat` is true. Default none.
   * @cpu
   */
  readonly down?: (name: Name, event: KeyboardEvent) => void;
  /** Runs as the last key of a name comes up. Default none. @cpu */
  readonly up?: (name: Name) => void;
}

export interface Keys<Name extends string> extends Disposable {
  /** Tells whether a key of `name` is down, or an on-screen button that called `press`. */
  held(name: Name): boolean;
  /** Returns 1 while `positive` is held, -1 while `negative` is, and 0 for neither or both. */
  axis(negative: Name, positive: Name): number;
  /** Holds `name` until called with false, for an on-screen button on a phone. */
  press(name: Name, down: boolean): void;
  /** Removes the listeners. Also `[Symbol.dispose]`. */
  destroy(): void;
}

/** Page controls that take keys themselves, such as Space on a button. */
const CONTROLS =
  'a[href], button, input, select, textarea, [contenteditable], [role=button], [role=slider]';

/**
 * Follows held keys by names of your own. Keys come from `KeyboardEvent.code`, a place on the
 * keyboard, so WASD stays together on any layout. Leaves every other key, those of a focused
 * control and shortcuts with Command to the page, and lets go of all when the page loses focus.
 *
 * @param bindings each name's keys, such as `{ ahead: ['KeyW', 'ArrowUp'], back: ['KeyS'] }`
 * @returns the held keys, which you destroy to remove the listeners
 */
export function keys<const Name extends string>(
  bindings: Readonly<Record<Name, readonly string[]>>,
  options: KeysOptions<Name> = {},
): Keys<Name> {
  const { target = window, down, up } = options;
  const names = new Map<string, Name>();
  for (const name in bindings) for (const code of bindings[name]) names.set(code, name);
  /** The name each key that is down holds, and each that `press` holds, under the name itself. */
  const holding = new Map<string, Name>();
  const held = (name: Name) => {
    for (const each of holding.values()) if (each === name) return true;
    return false;
  };

  const onDown = (event: KeyboardEvent) => {
    const { code, metaKey, repeat } = event;
    const name = names.get(code);
    if (name === undefined || metaKey) return;
    const focused = event.target as Partial<Element> | null;
    if (!holding.has(code) && focused?.closest?.(CONTROLS)) return;
    event.preventDefault();
    const first = !held(name);
    if (!repeat) holding.set(code, name);
    if (first || repeat) down?.(name, event);
  };
  const letGo = (code: string) => {
    const name = holding.get(code);
    if (name === undefined) return;
    holding.delete(code);
    if (!held(name)) up?.(name);
  };
  const letAllGo = () => {
    for (const code of holding.keys()) letGo(code);
  };

  const listening = new AbortController();
  const { signal } = listening;
  target.addEventListener('keydown', (event) => onDown(event as KeyboardEvent), { signal });
  target.addEventListener(
    'keyup',
    (event) => {
      const { code, key } = event as KeyboardEvent;
      // macOS sends no keyup for a key that comes up while Command is down
      if (key === 'Meta') letAllGo();
      else letGo(code);
    },
    { signal },
  );
  target.addEventListener('blur', letAllGo, { signal });

  const destroy = () => listening.abort();
  return {
    held,
    axis: (negative, positive) => Number(held(positive)) - Number(held(negative)),
    press(name, on) {
      if (on) holding.set(name, name);
      else letGo(name);
    },
    destroy,
    [Symbol.dispose]: destroy,
  };
}

/** Provides the stage to sent closures, `onFrame` and `attach`. */
export type Stage<S extends Scene> = AnyStage<S, Surface>;

/** Hosts a scene with `pause` and `resume` for a pause menu or a canvas outside the viewport. */
export type Hosted<S extends Scene> = AnyHosted<S, Surface>;

export interface HostOptions<S extends Scene> extends AnyHostOptions<S, Surface>, SurfaceOptions {
  /** Supplies the canvas for the scene. */
  readonly canvas: HTMLCanvasElement;
  /**
   * Requests these features when the adapter supports them, such as `timestamp-query`, beside
   * `indirect-first-instance`, which culled instances use. Default none.
   */
  readonly optionalFeatures?: Iterable<GPUFeatureName>;
}

/** How long a device must last, in milliseconds, for a host to replace it once lost. */
const SETTLED = 5000;

/**
 * Runs a scene on a canvas with a root, surface, frame loop and animation. `destroy` tears them
 * down in order. Use `send` to control the scene or `onFrame` to read it. Makes the scene again on a
 * new device when the browser takes its own, once the page shows, and calls `attach` again; a
 * device lost within five seconds goes to `onError` instead, as does the loss of a `device` or
 * `root` you supply. Throws if you supply both.
 *
 * @param createScene the scene file's `createScene`
 * @param hosting the scene's `options`, the canvas, the device or root, and what the page runs beside
 * the scene
 * @returns a hosted scene you send closures to and destroy
 */
export function host<Options, S extends Scene>(
  createScene: CreateScene<Options, S>,
  hosting: HostOptions<S> & SceneOptions<Options>,
): Hosted<S> {
  const { canvas, device, root: given, optionalFeatures = [] } = hosting;
  const report = hosting.onError ?? ((error: unknown) => console.error(error));
  if (device && given) {
    throw new Error('web.host accepts either device or root. A root already provides its device.');
  }

  let destroyed = false;
  let shown: Surface | undefined;

  const create = async () => {
    // Browsers take the devices of hidden pages, and may refuse them another
    if (shown && document.hidden) {
      await new Promise((visible) =>
        document.addEventListener('visibilitychange', visible, { once: true }),
      );
    }
    let restarts = false;
    const init = async () => {
      if (device) return tgpu.initFromDevice({ device });
      const root = await tgpu.init({
        device: { optionalFeatures: [...FEATURES, ...optionalFeatures] },
      });
      const since = performance.now();
      void root.device.lost.then(({ reason }) => {
        restarts = reason !== 'destroyed' && performance.now() - since > SETTLED;
        if (restarts) restart();
      });
      return root;
    };

    return mount(
      createScene,
      {
        ...hosting,
        onError: (error) => {
          if (!restarts) report(asError(error));
        },
      },
      {
        root: given ?? init,
        surface: (root) =>
          (shown = surface(root, canvas, {
            ...hosting,
            paused: shown?.paused ?? hosting.paused ?? false,
          })),
        watched: true,
      },
    );
  };

  const start = () => local(create, { onError: report });
  let owned = start();
  const restart = () => {
    if (destroyed) return;
    owned.destroy();
    owned = start();
  };
  const destroy = () => {
    destroyed = true;
    owned.destroy();
  };
  return {
    send: (...call) => owned.send(...call),
    run: (...call) => owned.run(...call),
    pause: () => owned.send((staged) => staged.surface.pause()),
    resume: () => owned.send((staged) => staged.surface.resume()),
    destroy,
    [Symbol.dispose]: destroy,
  };
}

export interface VideoOptions {
  /** Flips every frame left to right, as a mirror shows a front camera. Default false. */
  readonly mirrored?: boolean;
}

export interface Video extends videos.Source, Disposable {
  /** Stops watching the element for new frames. Leaves the element and its stream running. */
  destroy(): void;
}

/**
 * Reads a playing `<video>`, such as one showing `getUserMedia`'s camera, as a source for
 * `video.create`'s feed or `video.live`. Frames are numbered as the browser presents them. Readers
 * must submit in the task that imported the frame, as a frame loop does, because an imported video
 * frame expires when its task ends. A frame's `time` is its media time.
 *
 * @param element a video that plays, with its stream or file attached
 * @returns a source to attach to feeds and live views and destroy
 */
export function video(element: HTMLVideoElement, options: VideoOptions = {}): Video {
  const { mirrored = false } = options;
  const watched = typeof element.requestVideoFrameCallback === 'function';
  let presented = 0;
  let mediaTime = 0;
  let watching = 0;
  // Without frame callbacks, a frame is new when the playback time moves
  let counted = 0;
  let played = -1;
  // An imported frame expires as its task ends. Readers before the next microtask checkpoint, such
  // as one frame's feed and live view, share its import on each device
  const imports = new Map<GPUDevice, GPUExternalTexture>();

  const count = (_now: number, metadata: VideoFrameCallbackMetadata) => {
    presented += 1;
    mediaTime = metadata.mediaTime;
    watching = element.requestVideoFrameCallback(count);
  };
  if (watched) watching = element.requestVideoFrameCallback(count);

  const destroy = () => {
    if (watched) element.cancelVideoFrameCallback(watching);
  };

  const ready = () =>
    element.readyState >= element.HAVE_CURRENT_DATA &&
    element.videoWidth > 0 &&
    element.videoHeight > 0;
  // The frame showing before the first callback is number 1
  const serial = () => {
    if (watched) return presented + 1;
    if (element.currentTime !== played) {
      played = element.currentTime;
      counted += 1;
    }
    return counted;
  };

  return {
    latest(device, seen) {
      if (!ready()) return undefined;
      const newest = serial();
      if (newest === seen) return undefined;
      let texture = imports.get(device);
      if (!texture) {
        if (imports.size === 0) queueMicrotask(() => imports.clear());
        texture = device.importExternalTexture({ source: element });
        imports.set(device, texture);
      }
      return {
        texture,
        width: element.videoWidth,
        height: element.videoHeight,
        mirrored,
        serial: newest,
        time: watched && presented > 0 ? mediaTime : element.currentTime,
      };
    },

    destroy,
    [Symbol.dispose]: destroy,
  };
}
