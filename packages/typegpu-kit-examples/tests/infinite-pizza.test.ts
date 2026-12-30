import { expect, it } from 'vitest';
import { apply, identity, type Point } from '../src/infinite-pizza/plane.ts';
import { createView } from '../src/infinite-pizza/view.ts';

it('holds the slice under the finger, and its place in it, through long drags', () => {
  const view = createView(0);
  const under = (at: Point) => {
    const { map, word } = view.sliceAt(at);
    return { word, at: apply(map, at) };
  };
  for (let stroke = 0; stroke < 200; stroke++) {
    const at = (t: number): Point => [0.65 * Math.cos(stroke + t), 0.65 * Math.sin(2 * stroke - t)];
    view.drag(at(0), true);
    view.update(1 / 60, 0);
    const before = under(at(0));
    for (let i = 1; i <= 30; i++) {
      view.drag(at(i / 20), false);
      view.update(1 / 60, 0);
    }
    const after = under(at(1.5));
    expect(after.word).toEqual(before.word);
    expect(after.at[0]).toBeCloseTo(before.at[0], 5);
    expect(after.at[1]).toBeCloseTo(before.at[1], 5);
    view.release();
  }
});

it('gives the eight slices round a corner eight names', () => {
  const view = createView(0);
  const names = Array.from({ length: 8 }, (_, k) => {
    const angle = ((k + 0.5) * Math.PI) / 4;
    const { word } = view.sliceAt([0.3 * Math.cos(angle), 0.3 * Math.sin(angle)]);
    return word.join();
  });
  expect(new Set(names).size).toBe(8);
  expect(view.map).toEqual(identity);
});
