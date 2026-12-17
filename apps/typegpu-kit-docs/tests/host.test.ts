import { recordingRoot } from '@typegpu/kit/testing';
import { afterEach, expect, it, vi } from 'vitest';
import type { ExampleScene } from 'typegpu-kit-examples/contract';
import { host } from '../src/examples/host.ts';

afterEach(() => {
  vi.unstubAllGlobals();
});

/** A canvas that takes pointer events, 100 by 50 points. */
function fakeCanvas() {
  const captured = new Set<number>();
  const attributes = new Map<string, string>();
  const context = {
    configure: vi.fn(),
    unconfigure: vi.fn(),
    getCurrentTexture: () => ({ createView: () => ({}) }),
  };
  return Object.assign(new EventTarget(), {
    width: 100,
    height: 50,
    style: { touchAction: '', cursor: '' },
    clientWidth: 100,
    clientHeight: 50,
    setPointerCapture: (pointer: number) => void captured.add(pointer),
    hasPointerCapture: (pointer: number) => captured.has(pointer),
    toggleAttribute: () => {},
    getAttribute: (name: string) => attributes.get(name) ?? null,
    setAttribute: (name: string, value: string) => void attributes.set(name, value),
    hasAttribute: (name: string) => attributes.has(name),
    getContext: () => context,
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 100, height: 50 }),
  }) as unknown as HTMLCanvasElement;
}

/** Dispatches a pointer event on `target`, the primary mouse at (50, 25) unless `options` say. */
const point = (target: EventTarget, type: string, options: Record<string, unknown> = {}) =>
  target.dispatchEvent(
    Object.assign(new Event(type, { cancelable: true }), {
      pointerId: 1,
      pointerType: 'mouse',
      isPrimary: true,
      button: 0,
      buttons: 0,
      clientX: 50,
      clientY: 25,
      movementX: 0,
      movementY: 0,
      ...options,
    }),
  );

const yawOf = (scene: ExampleScene) => (scene.view!.goal as { yaw: number }).yaw;

it('hosts an example by key with its orbit connected, and a card with no input', async () => {
  vi.stubGlobal('window', { devicePixelRatio: 1 });
  vi.stubGlobal(
    'ResizeObserver',
    class {
      observe() {}
      disconnect() {}
    },
  );
  vi.stubGlobal('navigator', { gpu: { getPreferredCanvasFormat: () => 'bgra8unorm' } });
  const { root } = recordingRoot();
  const errors: unknown[] = [];

  const goalOf = async (input: 'page' | false) => {
    const canvas = fakeCanvas();
    const hosted = host('raymarch', canvas, {
      root,
      input,
      schedule: false,
      onError: (error) => errors.push(error),
    });
    const before = await hosted.run(({ scene, loop }) => {
      loop.run(0);
      return yawOf(scene);
    });
    point(canvas, 'pointerdown', { buttons: 1 });
    point(canvas, 'pointermove', { buttons: 1, clientX: 60 });
    const after = await hosted.run(({ scene }) => yawOf(scene));
    hosted.destroy();
    return after - before;
  };

  expect(await goalOf('page')).toBeCloseTo(-0.08);
  expect(await goalOf(false)).toBe(0);
  expect(errors).toEqual([]);
});
