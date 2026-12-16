import { afterEach, beforeAll, beforeEach, expect, it, vi } from 'vitest';
import { GRACE, live } from '../src/components/viz/figure.ts';

vi.mock('../src/components/viz/gpu.ts', () => ({
  onLost: () => {},
  build: async (_f: unknown, _c: unknown, module: { createScene: () => Fake }) => {
    const scene = module.createScene();
    return { scene, running: { playing: true, play() {}, redraw() {}, destroy: scene.destroy } };
  },
}));

interface Fake {
  value: number;
  frame(): void;
  destroy(): void;
}

let observers: { margin: string; change: (entries: { isIntersecting: boolean }[]) => void }[];
const seen = (margin: string, on: boolean) => {
  for (const each of observers) if (each.margin === margin) each.change([{ isIntersecting: on }]);
};
const settle = async () => {
  for (let i = 0; i < 4; i++) await vi.advanceTimersByTimeAsync(0);
};

beforeAll(() => import('../src/components/viz/gpu.ts'));

beforeEach(() => {
  vi.useFakeTimers();
  observers = [];
  vi.stubGlobal(
    'IntersectionObserver',
    class {
      readonly watching: (typeof observers)[number];
      constructor(change: (typeof observers)[number]['change'], init: IntersectionObserverInit) {
        this.watching = { margin: init.rootMargin ?? '', change };
        observers.push(this.watching);
      }
      observe() {}
      disconnect() {
        observers = observers.filter((each) => each !== this.watching);
      }
    },
  );
  vi.stubGlobal('document', Object.assign(new EventTarget(), { hidden: false }));
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

it('builds a figure near the screen, lets it go far away, and builds it again with what the reader set', async () => {
  const made: Fake[] = [];
  const createScene = () => {
    const scene: Fake = { value: 0, frame() {}, destroy: vi.fn() };
    made.push(scene);
    return scene;
  };
  const figure = { dataset: { viz: 'test' }, querySelector: () => ({}) } as unknown as HTMLElement;
  let set = 1;
  const shown = live(figure, async () => ({ createScene }), undefined, {
    ready: (scene) => void (scene.value = set),
  });

  seen('300px', true);
  seen('200% 0px', true);
  await settle();
  expect(made).toHaveLength(1);

  set = 5;
  seen('300px', false);
  seen('200% 0px', false);
  await vi.advanceTimersByTimeAsync(GRACE);
  expect(made[0].destroy).toHaveBeenCalledOnce();
  expect(shown.scene).toBeUndefined();

  seen('200% 0px', true);
  seen('300px', true);
  await settle();
  expect(shown.scene).toBe(made[1]);
  expect(made[1].value).toBe(5);
});
