import { describe, expect, it } from 'vitest';
import type { Cloth } from '../src/pull-to-refresh/cloth.ts';
import type { Grip } from '../src/pull-to-refresh/grip.ts';
import { layoutFor } from '../src/pull-to-refresh/layout.ts';
import { createRig, type Aim, type Mode } from '../src/pull-to-refresh/rig.ts';
import { createShow } from '../src/pull-to-refresh/show.ts';

const RATE = 60;

/** Plays the show on a rig whose cloth only takes orders, and lists the modes it goes through. */
function play(aspect: number, seconds: number) {
  const layout = layoutFor(aspect);
  let hooked = 0;
  const cloth = {
    hook: (_: number, on: boolean) => (hooked += on ? 1 : -1),
    relay() {},
    substepsIn: (steps: number) => steps * 4,
    rig: { write() {} },
  } as unknown as Cloth;
  const rig = createRig(cloth, { grab() {} } as unknown as Grip, layout, () => {});
  const show = createShow();
  const modes: Mode[] = [];
  const brought: number[] = [];
  for (let frame = 0; frame < seconds * RATE; frame++) {
    const { x, y, landed, left, holds } = show.update(1 / RATE, layout);
    const at: Aim = (z) => [x, y, z];
    if (left) rig.letGo();
    if (landed) rig.grab(at, [0, 0, 3]);
    else if (holds && rig.holding) rig.drag(at);
    rig.update(2, frame / RATE, { wind: 0, stretch: 1 });
    if (modes.at(-1) !== rig.mode) {
      modes.push(rig.mode);
      brought.push(rig.brought);
    }
  }
  return { layout, modes, brought, rig, hooked };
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
