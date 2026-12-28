import type { TgpuRoot } from 'typegpu';
import { afterEach, describe, expect, expectTypeOf, it, onTestFinished, vi } from 'vitest';
import { frames, type Frame, type Surface } from '../src/index.ts';
import * as native from '../src/native.ts';
import { recordingRoot, steppedSchedule } from '../src/testing.ts';
import * as web from '../src/web.ts';

type Resize = (entries: unknown[]) => void;

/** The web surface presents by itself, so its views read no frame. */
const stub = {} as Frame;
const format: GPUTextureFormat = 'bgra8unorm';
const settle = () => new Promise((resolve) => setTimeout(resolve, 0));

function fakePage() {
  let resize: Resize | undefined;
  vi.stubGlobal('window', { devicePixelRatio: 2 });
  vi.stubGlobal('document', { hidden: false });
  vi.stubGlobal(
    'ResizeObserver',
    class {
      constructor(callback: Resize) {
        resize = callback;
      }
      observe() {}
      disconnect() {}
    },
  );
  const context = {
    configure: vi.fn(),
    unconfigure: vi.fn(),
    getCurrentTexture: vi.fn(() => ({ createView: () => ({}) })),
  };
  const canvas = {
    width: 300,
    height: 150,
    getContext: () => context,
    getBoundingClientRect: () => ({ width: 400, height: 300 }),
  } as unknown as HTMLCanvasElement;
  const layout = (width: number, height: number) =>
    resize?.([{ devicePixelContentBoxSize: [{ inlineSize: width, blockSize: height }] }]);
  return { canvas, context, layout };
}

afterEach(() => {
  vi.unstubAllGlobals();
});

/** A scene whose options may be left out takes none. */
const empty = (_root: TgpuRoot, _surface: Surface, options: { label?: string } = {}) => ({
  label: options.label ?? 'none',
  frame() {},
  destroy() {},
});
const sent = () => {
  throw new Error('sent');
};
const broken = () => {
  throw new Error('create');
};
const device = () => ({ importExternalTexture: vi.fn(() => ({}) as GPUExternalTexture) });

describe('surface', () => {
  it('sizes the canvas from its layout, resizing at the next view and capping the ratio', () => {
    const { root } = recordingRoot();
    const { canvas, layout } = fakePage();
    const surface = web.surface(root, canvas, { format });
    expect([canvas.width, canvas.height, surface.width, surface.height]).toEqual([
      800, 600, 800, 600,
    ]);

    const sizes: number[][] = [];
    const loop = frames.create(root, (frame) => {
      sizes.push([surface.width, canvas.width]);
      surface.view(frame);
      sizes.push([surface.width, canvas.width]);
    });
    loop.run(0);
    layout(1000, 700);
    expect(canvas.width).toBe(800);
    loop.run(1);
    expect(sizes).toEqual([
      [800, 800],
      [800, 800],
      [1000, 800],
      [1000, 1000],
    ]);

    vi.stubGlobal('window', { devicePixelRatio: 3 });
    layout(1170, 2532);
    surface.view(stub);
    expect([canvas.width, canvas.height, surface.pixelRatio]).toEqual([780, 1688, 2]);
    vi.stubGlobal('window', { devicePixelRatio: 1.5 });
    layout(585, 1266);
    expect(surface.pixelRatio).toBe(1.5);

    // An element laid out at zero keeps the canvas size
    const hidden = fakePage().canvas;
    Object.assign(hidden, {
      width: 640,
      height: 480,
      getBoundingClientRect: () => ({ width: 0, height: 0 }),
    });
    const kept = web.surface(root, hidden, { format });
    expect([hidden.width, hidden.height, kept.width, kept.height]).toEqual([640, 480, 640, 480]);
  });

  it('keeps a fixed size whatever the layout, and follows the layout again without one', () => {
    const { root } = recordingRoot();
    const { canvas, layout } = fakePage();
    const fixed = web.surface(root, canvas, { format, size: { width: 2560, height: 1440 } });
    vi.stubGlobal('window', { devicePixelRatio: 3 });
    layout(1170, 2532);
    fixed.view(stub);
    expect([canvas.width, canvas.height, fixed.width, fixed.pixelRatio]).toEqual([
      2560, 1440, 2560, 1,
    ]);

    vi.stubGlobal('window', { devicePixelRatio: 2 });
    const surface = web.surface(root, canvas, { format });
    surface.setSize({ width: 1920, height: 1080, pixelRatio: 1.5 });
    expect([surface.width, surface.pixelRatio, canvas.width]).toEqual([1920, 1.5, 800]);
    surface.view(stub);
    expect([canvas.width, canvas.height]).toEqual([1920, 1080]);
    layout(1000, 700);
    surface.setSize(undefined);
    surface.view(stub);
    expect([canvas.width, canvas.height, surface.pixelRatio]).toEqual([1000, 700, 2]);
  });

  it('follows setMaxPixelRatio and rejects sizes and ratios it cannot draw, before configuring', () => {
    const { root } = recordingRoot();
    const { canvas, context } = fakePage();
    vi.stubGlobal('window', { devicePixelRatio: 3 });
    const limit = root.device.limits.maxTextureDimension2D;
    for (const size of [
      { width: 0, height: 100 },
      { width: 100.5, height: 100 },
      { width: limit + 1, height: 100 },
    ]) {
      expect(() => web.surface(root, canvas, { format, size })).toThrow(/whole pixels/);
    }
    for (const bad of [0, -2, Number.NaN, Number.POSITIVE_INFINITY]) {
      expect(() => web.surface(root, canvas, { format, maxPixelRatio: bad })).toThrow(RangeError);
    }
    expect(context.configure).not.toHaveBeenCalled();

    const surface = web.surface(root, canvas, { format, maxPixelRatio: 1 });
    expect([surface.width, surface.height, surface.pixelRatio]).toEqual([400, 300, 1]);
    surface.setMaxPixelRatio(2);
    expect([surface.width, surface.height, surface.pixelRatio, canvas.width]).toEqual([
      800, 600, 2, 400,
    ]);
    surface.view(stub);
    expect([canvas.width, canvas.height]).toEqual([800, 600]);
    expect(() => surface.setMaxPixelRatio(Number.NaN)).toThrow(RangeError);
    expect(() => surface.setSize({ width: 10, height: 10, pixelRatio: 0 })).toThrow(/above 0/);

    // An earlier surface on the canvas leaves it configured for a later one
    const later = web.surface(root, canvas, { format });
    surface.destroy();
    expect(context.unconfigure).not.toHaveBeenCalled();
    later.destroy();
    expect(context.unconfigure).toHaveBeenCalledOnce();
    expectTypeOf(web.surface).returns.toExtend<Surface>();
    expectTypeOf(native.surface).returns.toExtend<Surface>();
  });
});

type Input = Partial<PointerEvent & WheelEvent>;

/** An element that runs every listener of an event's type, as a pointer and controls share it. */
function element(rect = { left: 0, top: 0, width: 100, height: 100 }) {
  type Listening = { signal: AbortSignal };
  const listeners: [string, (event: Input) => void, Listening][] = [];
  const target = {
    clientHeight: 100,
    style: { touchAction: 'auto' },
    getBoundingClientRect: () => rect,
    setPointerCapture: vi.fn(),
    addEventListener: (type: string, listener: (event: Input) => void, on: Listening) =>
      listeners.push([type, listener, on]),
  } as unknown as HTMLElement;
  const send = (type: string, event: Input) => {
    for (const [on, listener, { signal }] of listeners)
      if (on === type && !signal.aborted) listener({ preventDefault: vi.fn(), ...event });
  };
  return { element: target, send, has: (type: string) => listeners.some(([on]) => on === type) };
}

const goal = (distance = 8) => ({
  goal: {
    yaw: 0,
    pitch: 0,
    distance,
    // A view as tall as the distance to its target
    fov: 2 * Math.atan(0.5),
    target: [0, 0, 0] as [number, number, number],
  },
});

describe('orbit controls', () => {
  it('zoom with a pinch and orbit with one finger that reports no movement, then give touch back', () => {
    const { element: el, send } = element();
    const orbit = goal();
    const controls = web.orbitControls(orbit, el);
    expect(el.style.touchAction).toBe('none');
    send('pointerdown', { pointerId: 1, clientX: 100, clientY: 100 });
    send('pointerdown', { pointerId: 2, clientX: 200, clientY: 100 });
    send('pointermove', { pointerId: 2, clientX: 300, clientY: 100, buttons: 1, movementX: 100 });
    expect(orbit.goal).toMatchObject({ yaw: 0, pitch: 0, distance: 4 });
    // WebKit reports a touch's movementX as 0, and a lost capture may end a finger without pointerup
    send('lostpointercapture', { pointerId: 2 });
    send('pointermove', { pointerId: 1, clientX: 110, clientY: 100, buttons: 1, movementX: 0 });
    expect(orbit.goal.yaw).toBeCloseTo(-0.08);
    expect(orbit.goal.distance).toBe(4);
    // An object being dragged by the same finger keeps the view still
    controls.paused = true;
    send('pointermove', { pointerId: 1, clientX: 150, clientY: 100, buttons: 1 });
    send('wheel', { deltaY: 100 });
    controls.paused = false;
    send('pointermove', { pointerId: 1, clientX: 160, clientY: 100, buttons: 1 });
    expect(orbit.goal.yaw).toBeCloseTo(-0.16);
    expect(orbit.goal.distance).toBe(4);
    controls[Symbol.dispose]();
    expect(el.style.touchAction).toBe('auto');
    send('wheel', { deltaY: 100 });
    expect(orbit.goal.distance).toBe(4);
  });

  it('orbit with the secondary button and two fingers, leaving the primary button to others', () => {
    const { element: el, send, has } = element();
    const orbit = goal();
    web.orbitControls(orbit, el, { button: 'secondary' });
    expect(has('contextmenu')).toBe(true);
    send('pointerdown', { pointerId: 1, clientX: 100, clientY: 100 });
    send('pointermove', { pointerId: 1, clientX: 110, clientY: 100, buttons: 1, movementX: 10 });
    expect(orbit.goal.yaw).toBe(0);
    send('pointermove', { pointerId: 1, clientX: 120, clientY: 100, buttons: 2, movementX: 10 });
    expect(orbit.goal.yaw).toBeCloseTo(-0.08);
    send('pointerup', { pointerId: 1 });
    // Spreading from 100 to 200 pixels halves the distance; the midpoint moves 50 pixels
    send('pointerdown', { pointerId: 2, clientX: 100, clientY: 100 });
    send('pointerdown', { pointerId: 3, clientX: 200, clientY: 100 });
    send('pointermove', { pointerId: 3, clientX: 300, clientY: 100, buttons: 1, movementX: 100 });
    expect(orbit.goal.distance).toBe(4);
    expect(orbit.goal.yaw).toBeCloseTo(-0.08 - 50 * 0.008);
  });

  it('pan with the secondary button, orbit with the middle, zoom at zoomSpeed and say when they moved', () => {
    const { element: el, send } = element();
    const orbit = goal(10);
    const onChange = vi.fn();
    const controls = web.orbitControls(orbit, el, { pan: true, zoomSpeed: 0.01, onChange });
    send('pointerdown', { pointerId: 1, clientX: 0, clientY: 0 });
    send('pointermove', { pointerId: 1, buttons: 2, movementX: 10, movementY: 20 });
    expect(orbit.goal.yaw).toBe(0);
    orbit.goal.target.forEach((value, i) => expect(value).toBeCloseTo([-1, 2, 0][i]!));
    // Zooms out from the pointer, a quarter of the view right of its middle
    send('wheel', { deltaY: 100, clientX: 75, clientY: 50 });
    expect(orbit.goal.distance).toBeCloseTo(10 * Math.E);
    expect(orbit.goal.target[0]).toBeCloseTo(-1 - 2.5 * (Math.E - 1));
    expect(onChange).toHaveBeenCalledTimes(2);
    controls.destroy();
    expect(() =>
      web.orbitControls({ goal: { yaw: 0, pitch: 0, distance: 1 } }, el, { pan: true }),
    ).toThrow(/goal\.target and goal\.fov/);

    const middle = element();
    const turned = goal(10);
    web.orbitControls(turned, middle.element, { button: 'middle', pan: true });
    middle.send('pointerdown', { pointerId: 1, clientX: 0, clientY: 0 });
    middle.send('pointermove', { pointerId: 1, buttons: 1, movementX: 10, movementY: 10 });
    expect(turned.goal).toMatchObject({ yaw: 0, target: [0, 0, 0] });
    middle.send('pointermove', { pointerId: 1, buttons: 4, movementX: 10, movementY: 0 });
    expect(turned.goal.yaw).toBeCloseTo(-0.08);
    const press = { button: 1, preventDefault: vi.fn() };
    middle.send('mousedown', press);
    middle.send('contextmenu', press);
    expect(press.preventDefault).toHaveBeenCalledTimes(2);
  });

  it('leave vertical swipes and the plain wheel to a page that scrolls, also through a borrowed pointer', () => {
    const { element: el, send } = element();
    const orbit = goal();
    web.orbitControls(orbit, el, { page: true });
    expect(el.style.touchAction).toBe('pan-y');
    send('wheel', { deltaY: 100 });
    expect(orbit.goal.distance).toBe(8);
    // A trackpad's pinch that spreads the fingers by a fifth, as browsers report it
    const pinch = { deltaY: -100 * Math.log(1.2), ctrlKey: true, preventDefault: vi.fn() };
    send('wheel', pinch);
    expect(orbit.goal.distance).toBeCloseTo(8 / 1.2);
    expect(pinch.preventDefault).toHaveBeenCalled();
    // A notch of a mouse wheel with Ctrl held
    send('wheel', { deltaY: 100, ctrlKey: true });
    expect(orbit.goal.distance).toBeCloseTo((8 / 1.2) * Math.exp(0.3));

    // A borrowed pointer keeps touch-action and capture, and its own page to the wheel
    const shared = element();
    const borrowed = goal();
    const input = web.pointer(shared.element, { page: true });
    const controls = web.orbitControls(borrowed, shared.element, { pointer: input });
    expect(shared.element.style.touchAction).toBe('pan-y');
    shared.send('pointerdown', { pointerId: 1, clientX: 0, clientY: 0, buttons: 1 });
    shared.send('pointermove', { pointerId: 1, clientX: 10, clientY: 0, buttons: 1 });
    expect(shared.element.setPointerCapture).toHaveBeenCalledOnce();
    expect(borrowed.goal.yaw).toBeCloseTo(-0.08);
    shared.send('wheel', { deltaY: 100 });
    expect(borrowed.goal.distance).toBeCloseTo(8 * Math.exp(0.1));
    input.destroy();
    controls.destroy();
    expect(shared.element.style.touchAction).toBe('auto');
  });
});

it('reports the pointer from 0 to 1 across the element, +y down, through a drag, and its zooms', () => {
  const { element: el, send } = element({ left: 100, top: 50, width: 400, height: 200 });
  const seen: [string, number, number][] = [];
  const zooms: number[] = [];
  const move = vi.fn();
  const pointer = web.pointer(el, {
    move,
    down: (x, y) => seen.push(['down', x, y]),
    up: (x, y) => seen.push(['up', x, y]),
    leave: () => seen.push(['leave', 0, 0]),
    zoom: (by) => zooms.push(by),
  });
  expect(el.style.touchAction).toBe('none');
  send('pointermove', { clientX: 200, clientY: 100, buttons: 0 });
  expect([pointer.x, pointer.y, pointer.over]).toEqual([0.25, 0.25, true]);
  send('pointerdown', { pointerId: 1, clientX: 300, clientY: 200, buttons: 1 });
  send('pointermove', { clientX: 700, clientY: 250, buttons: 1 });
  expect(move).toHaveBeenLastCalledWith(1.5, 1, expect.anything());
  send('pointerleave', { buttons: 1 });
  expect([pointer.x, pointer.y, pointer.over, pointer.buttons]).toEqual([1.5, 1, true, 1]);
  send('pointerup', { clientX: 700, clientY: 250, buttons: 0 });
  send('pointerleave', { buttons: 0 });
  expect(pointer.over).toBe(false);
  expect(el.setPointerCapture).toHaveBeenCalledWith(1);
  expect(seen).toEqual([
    ['down', 0.5, 0.75],
    ['up', 1.5, 1],
    ['leave', 0, 0],
  ]);

  send('wheel', { deltaY: 100 });
  send('pointerdown', { pointerId: 1, clientX: 200, clientY: 0 });
  send('pointerdown', { pointerId: 2, clientX: 300, clientY: 0 });
  send('pointermove', { pointerId: 2, clientX: 400, clientY: 0 });
  // One finger left zooms nothing
  send('pointerup', { pointerId: 2, clientX: 400, clientY: 0 });
  send('pointermove', { pointerId: 1, clientX: 0, clientY: 0 });
  expect(zooms).toEqual([Math.exp(0.1), 0.5]);
  pointer.destroy();
  expect(el.style.touchAction).toBe('auto');
});

it('holds keys by name until the last comes up, the page loses focus or Command hides a release', () => {
  const page = new EventTarget();
  const seen: string[] = [];
  const keys = web.keys(
    { ahead: ['KeyW', 'ArrowUp'], back: ['KeyS'] },
    {
      target: page as Window,
      down: (name, { repeat }) => seen.push(`${name} ${repeat ? 'again' : 'down'}`),
      up: (name) => seen.push(`${name} up`),
    },
  );
  const send = (type: string, init: Partial<KeyboardEvent> = {}, focused = false) => {
    const event = Object.assign(new Event(type, { cancelable: true }), init);
    const target = { closest: () => (focused ? {} : null) };
    Object.defineProperty(event, 'target', { value: target });
    page.dispatchEvent(event);
    return event.defaultPrevented;
  };
  expect(send('keydown', { code: 'KeyW' })).toBe(true);
  send('keydown', { code: 'KeyW', repeat: true });
  send('keydown', { code: 'ArrowUp' });
  send('keyup', { code: 'KeyW' });
  expect([keys.held('ahead'), keys.axis('back', 'ahead')]).toEqual([true, 1]);
  send('keydown', { code: 'KeyS' });
  expect(keys.axis('back', 'ahead')).toBe(0);
  send('blur');
  expect(keys.held('ahead') || keys.held('back')).toBe(false);
  expect(seen).toEqual(['ahead down', 'ahead again', 'back down', 'ahead up', 'back up']);

  // Keys of a focused control, shortcuts and other keys stay the page's
  expect(send('keydown', { code: 'KeyW' }, true)).toBe(false);
  expect(send('keydown', { code: 'KeyS', metaKey: true })).toBe(false);
  expect(send('keydown', { code: 'KeyQ' })).toBe(false);
  expect(keys.held('ahead') || keys.held('back')).toBe(false);
  send('keydown', { code: 'KeyW' });
  send('keyup', { code: 'MetaLeft', key: 'Meta' });
  expect(keys.held('ahead')).toBe(false);

  keys.press('back', true);
  expect(keys.axis('back', 'ahead')).toBe(-1);
  keys.press('back', false);
  expect(keys.held('back')).toBe(false);
  keys.destroy();
  send('keydown', { code: 'KeyW' });
  expect(keys.held('ahead')).toBe(false);
  // @ts-expect-error only names it was given
  expect(keys.held('up')).toBe(false);
});

/** A scene as the examples write one: it clears the canvas and counts its frames. */
function counting(_root: TgpuRoot, surface: Surface, options: { label: string }) {
  let count = 0;
  return {
    label: options.label,
    destroy: vi.fn(),
    get frames() {
      return count;
    },
    frame(frame: Frame) {
      count += 1;
      frame.encoder.beginRenderPass({ colorAttachments: [{ view: surface.view(frame) }] }).end();
    },
  };
}

describe('host', () => {
  it('runs a scene on the canvas, with page code after each frame, until destroyed', async () => {
    const { root, log } = recordingRoot();
    const { canvas, context } = fakePage();
    const display = steppedSchedule();
    const seen: string[] = [];
    const hosted = web.host(counting, {
      options: { label: 'reef' },
      canvas,
      device: root.device,
      format,
      schedule: display,
      onFrame: ({ scene }, { time, dt }) =>
        seen.push(`${scene.label} ${scene.frames} ${time} ${dt}`),
    });
    hosted.send(({ scene }) => seen.push(`sent ${scene.frames}`));
    await settle();
    display.step(1000, 1062.5);
    hosted.pause();
    expect(await hosted.run(({ surface }) => surface.paused)).toBe(true);
    display.step(2000, 9000);
    hosted.resume();
    await settle();
    display.step(9500, 9562.5);
    expect(seen).toEqual([
      'sent 0',
      'reef 1 0 0',
      'reef 2 0.0625 0.0625',
      'reef 3 0.0625 0',
      'reef 4 0.125 0.0625',
    ]);
    expect(log.submissions).toBe(4);
    const made = await hosted.run(({ scene }) => scene);
    hosted.destroy();
    await settle();
    expect(made.destroy).toHaveBeenCalledOnce();
    expect(context.unconfigure).toHaveBeenCalledOnce();
    expect(display.waiting).toBe(false);

    const capped = steppedSchedule();
    const at60 = web.host(counting, {
      options: { label: 'reef' },
      canvas,
      device: root.device,
      format,
      schedule: capped,
      maxRate: () => 60,
    });
    await settle();
    capped.step(1000, 1008.3, 1016.7, 1025);
    expect(log.submissions).toBe(6);
    at60.destroy();
  });

  it('runs on a root it is given, without frames of its own, and leaves the root alive', async () => {
    const { root } = recordingRoot();
    const { canvas } = fakePage();
    const destroyRoot = vi.spyOn(root, 'destroy');
    const order: string[] = [];
    const hosted = web.host(counting, {
      options: { label: 'reef' },
      canvas,
      root,
      format,
      schedule: false,
      attach: ({ scene }) => {
        order.push(`attach ${scene.label}`);
        return { destroy: () => order.push('detach') };
      },
    });
    await hosted.run(({ loop }) => loop.run(0));
    expect(await hosted.run(({ scene }) => scene.frames)).toBe(1);
    hosted.destroy();
    await settle();
    expect(order).toEqual(['attach reef', 'detach']);
    expect(destroyRoot).not.toHaveBeenCalled();

    const bare = web.host(empty, { canvas, root, format, schedule: false });
    expect(await bare.run(({ scene }) => scene.label)).toBe('none');
    bare.destroy();
    // @ts-expect-error a scene that needs options takes them
    const needing = () => web.host(counting, { canvas, root });
    void needing;
    expect(() =>
      web.host(counting, { options: { label: 'reef' }, canvas, root, device: root.device }),
    ).toThrow(/either device or root/);
  });

  it('makes the scene again on a new device when its own is lost, and stops when that fails', async () => {
    vi.useFakeTimers({ toFake: ['performance'] });
    onTestFinished(() => void vi.useRealTimers());
    const { canvas } = fakePage();
    const display = steppedSchedule();
    const devices = Array.from({ length: 3 }, () => {
      const { root } = recordingRoot();
      const { promise: lost, resolve } = Promise.withResolvers<GPUDeviceLostInfo>();
      Object.defineProperty(root.device, 'lost', { value: lost });
      return { root, lose: () => resolve({ reason: 'unknown', message: 'reset' } as never) };
    });
    let made = 0;
    const adapter = {
      features: new Set(['indirect-first-instance']),
      requestDevice: async () => devices[made++]!.root.device,
    };
    vi.stubGlobal('navigator', { gpu: { requestAdapter: async () => adapter } });
    const onError = vi.fn();
    const attached: string[] = [];
    const hosted = web.host(counting, {
      options: { label: 'reef' },
      canvas,
      format,
      schedule: display,
      onError,
      attach: ({ scene }) => {
        attached.push(scene.label);
        return () => attached.push('detach');
      },
    });
    const first = await hosted.run(({ scene }) => scene);
    display.step(0);
    hosted.pause();
    vi.advanceTimersByTime(10_000);
    devices[0]!.lose();
    await settle();
    expect(first.destroy).toHaveBeenCalledOnce();
    expect(attached).toEqual(['reef', 'detach', 'reef']);
    expect(await hosted.run(({ surface }) => surface.paused)).toBe(true);
    hosted.resume();
    await settle();
    display.step(16, 32);
    expect(await hosted.run(({ scene }) => scene.frames)).toBe(2);
    expect(onError).not.toHaveBeenCalled();

    // Lost at once, so the scene itself may be why
    devices[1]!.lose();
    await settle();
    expect(made).toBe(2);
    expect(onError).toHaveBeenCalledOnce();
    hosted.destroy();
  });

  it('reports what throws, keeps drawing past sent closures and stops once at the device', async () => {
    const { root } = recordingRoot();
    const { canvas, context } = fakePage();
    const display = steppedSchedule();
    const events = new EventTarget();
    Object.assign(root.device, { addEventListener: events.addEventListener.bind(events) });
    const onError = vi.fn();
    const hosted = web.host(counting, {
      options: { label: 'reef' },
      canvas,
      device: root.device,
      format,
      schedule: display,
      onError,
    });
    hosted.send(sent);
    hosted.send(sent);
    await settle();
    display.step(0);
    const uncaptured = () =>
      events.dispatchEvent(
        Object.assign(new Event('uncapturederror'), { error: { message: 'bad' } }),
      );
    uncaptured();
    uncaptured();
    display.step(16);
    expect(onError.mock.calls.map(([error]) => (error as Error).message)).toEqual([
      'sent',
      'sent',
      'bad',
    ]);
    expect(await hosted.run(({ scene }) => scene.frames)).toBe(1);
    expect(display.waiting).toBe(false);

    // A scene that throws as it is made releases the canvas
    hosted.destroy();
    await settle();
    context.unconfigure.mockClear();
    web.host(broken, { canvas, device: root.device, format, schedule: false, onError });
    await settle();
    expect(onError.mock.calls.at(-1)?.[0]).toMatchObject({ message: 'create' });
    expect(context.unconfigure).toHaveBeenCalledOnce();
  });
});

it('paces frames so the GPU has at most inFlight frames of work unfinished', async () => {
  const display = steppedSchedule();
  vi.stubGlobal('requestAnimationFrame', display.request);
  vi.stubGlobal('cancelAnimationFrame', display.cancel);
  const finish: (() => void)[] = [];
  const queue = {
    onSubmittedWorkDone: () =>
      new Promise<undefined>((resolve) => finish.push(() => resolve(undefined))),
  };
  const { root } = recordingRoot();
  const times: number[] = [];
  const loop = frames.create(root, ({ time }) => times.push(time));
  const animation = frames.animate(loop, { schedule: web.paced(queue, { inFlight: 2 }) });
  const waits = async (fence?: number) => {
    if (fence !== undefined) finish[fence]!();
    await settle();
    return display.waiting;
  };

  expect(display.waiting).toBe(true);
  display.step(0);
  // The second frame waits for what was submitted before the first
  expect(display.waiting).toBe(false);
  expect(await waits(0)).toBe(true);
  display.step(10);
  // The third waits for the first frame's work
  expect(await waits()).toBe(false);
  expect(await waits(2)).toBe(false);
  expect(await waits(1)).toBe(true);
  display.step(20);
  // Destroyed while a frame waits for the GPU, it asks for no frame once the work is done
  animation.destroy();
  expect(await waits(3)).toBe(false);
  expect(times).toEqual([0, 0.01, 0.02]);
  expect(web.paced(queue, { inFlight: 1 })).toBeDefined();
  expect(() => web.paced(queue, { inFlight: 0 })).toThrow('above 0');
  expect(() => web.paced(queue, { inFlight: 1.5 })).toThrow('integer');
});

it('imports a video frame once per device for the readers of one task', async () => {
  const video = {
    readyState: 4,
    HAVE_CURRENT_DATA: 2,
    videoWidth: 4,
    videoHeight: 2,
    currentTime: 1,
  };
  const [one, two] = [device(), device()];
  const source = web.video(video as HTMLVideoElement);
  const read = (from: typeof one, seen?: number) =>
    source.latest(from as unknown as GPUDevice, seen)?.texture;
  const shown = read(one);
  expect(read(one, 0)).toBe(shown);
  expect(read(two)).not.toBe(shown);
  expect(read(one, 1)).toBeUndefined();
  await Promise.resolve();
  expect(read(one)).not.toBe(shown);
  expect(one.importExternalTexture).toHaveBeenCalledTimes(2);
  expect(two.importExternalTexture).toHaveBeenCalledOnce();
});
