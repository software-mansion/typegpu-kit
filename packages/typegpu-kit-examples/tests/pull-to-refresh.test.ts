import { describe, expect, it } from 'vitest';
import type { Cloth } from '../src/pull-to-refresh/cloth.ts';
import type { Grip } from '../src/pull-to-refresh/grip.ts';
import { layoutFor } from '../src/pull-to-refresh/layout.ts';
import { createRig, type Aim, type Mode } from '../src/pull-to-refresh/rig.ts';
import { createScene } from '../src/pull-to-refresh/scene.ts';
import { createShow } from '../src/pull-to-refresh/show.ts';
import { building } from './utils/examples.ts';

const RATE = 60;
const at =
  (x: number, y: number): Aim =>
  (z) => [x, y, z];

/** A rig whose cloth only takes orders. */
function rigged(aspect: number) {
  const layout = layoutFor(aspect);
  const count = { hooked: 0 };
  const cloth = {
    hook: (_: number, on: boolean) => (count.hooked += on ? 1 : -1),
    relay() {},
    substepsIn: (steps: number) => steps * 4,
    rig: { write() {} },
  } as unknown as Cloth;
  const rig = createRig(cloth, { grab() {} } as unknown as Grip, layout, () => {});
  return { layout, count, rig };
}

/** Plays the show on a rig, and lists the modes it goes through. */
function play(aspect: number, seconds: number) {
  const { layout, count, rig } = rigged(aspect);
  const show = createShow();
  const modes: Mode[] = [];
  const brought: number[] = [];
  for (let frame = 0; frame < seconds * RATE; frame++) {
    const { x, y, landed, left, holds } = show.update(1 / RATE, layout);
    if (left) rig.letGo();
    if (landed) rig.grab(at(x, y), [0, 0, 3]);
    else if (holds && rig.holding) rig.drag(at(x, y));
    rig.update(2, frame / RATE, { wind: 0, stretch: 1 });
    if (modes.at(-1) !== rig.mode) {
      modes.push(rig.mode);
      brought.push(rig.brought);
    }
  }
  return { layout, modes, brought, rig, hooked: count.hooked };
}

const ROUND = [
  ['calm', 'held', 'winding'], // a pull
  ['calm', 'held', 'hanging', 'winding'], // the wrong way
  ['calm', 'held', 'spinning', 'winding'], // a yank
  ['calm', 'held', 'hanging', 'fallen', 'loading', 'fresh', 'winding', 'calm'], // too far
].flat();

describe('pull to refresh shows all it does on every shape of view', () => {
  it.each([0.46, 0.75, 0.8, 1, 1.6, 1.78, 3.2])('%f times as wide as tall', (aspect) => {
    const { modes, brought, rig, hooked, layout } = play(aspect, 14.7);
    expect(modes).toEqual(ROUND);
    expect(brought[2]).toBe(1);
    expect(brought[10]).toBeGreaterThan(3);
    expect(rig.loose).toBe(0);
    expect(hooked).toBeGreaterThanOrEqual(0);
    expect(layout.size.x).toBeLessThanOrEqual(256);
    expect(layout.size.x * layout.size.y).toBeLessThanOrEqual(41_000);
  });

  it('opens each round on the posts the first one opened on', () => {
    const { rig, layout } = play(1.6, 14.7);
    expect((rig.rows * layout.columns) % 12).toBe(0);
  });
});

/** Pulls the middle of the page down by `far` in a third of a second. */
const pull = (rig: ReturnType<typeof rigged>['rig'], far: number) => {
  rig.grab(at(0, 0.3), [0, 0, 3]);
  for (let i = 1; i <= 20; i++) {
    rig.drag(at(0, 0.3 - (far * i) / 20));
    rig.update(2, i / RATE, { wind: 0, stretch: 1 });
  }
};

describe('pull to refresh minds what the finger holds', () => {
  it('lets go of the roll when the finger found only the wall', () => {
    const { rig } = rigged(1.6);
    rig.grab(at(0, 0.3), [0, 0, 3]);
    rig.miss();
    for (let i = 0; i < 60; i++) {
      rig.drag(at(0, -0.9));
      rig.update(2, i / RATE, { wind: 0, stretch: 1 });
    }
    expect(rig).toMatchObject({ mode: 'calm', rows: 0, share: 0, loose: 0 });
  });

  it('starts over on a new layout', () => {
    const { rig } = rigged(1.6);
    pull(rig, 0.9);
    rig.letGo();
    for (let i = 0; i < 60; i++) rig.update(2, i / RATE, { wind: 0, stretch: 1 });
    expect(rig.brought).toBe(1);
    rig.fit(layoutFor(0.5));
    expect(rig).toMatchObject({ mode: 'calm', rows: 0, share: 0, brought: 0, loose: 0 });
  });

  it('takes a touch in the middle of its show, and a resize in the middle of the touch', async () => {
    const { scene, surface, log, run, end } = await building('pull-to-refresh', createScene)();
    await run(90, 1 / RATE);
    const { pipelines } = log;
    const { pointing } = scene;
    for (let i = 0; i < 40; i++) {
      pointing.drag!(0.5, 0.3 + i / 80, i === 0);
      if (i === 20) surface.setSize({ width: 36, height: 64 });
      await run(1, 1 / RATE);
    }
    pointing.end!();
    await run(30, 1 / RATE);
    expect(log.pipelines).toBe(pipelines);
    end();
  });
});
