import * as text from '../../src/text/text.ts';
import { expect, it } from 'vitest';

const RADIUS = 10;
const SIDE = 24;

/** Draws every character but a space as a disc of `RADIUS` pixels standing on the baseline. */
const discs: text.Drawer = {
  emSize: 40,
  ascender: 30,
  descender: -10,
  capHeight: 20,
  draw(character) {
    if (character === ' ') {
      return { advance: 12, width: 0, height: 0, left: 0, top: 0, coverage: [] };
    }
    const coverage = Array.from({ length: SIDE * SIDE }, (_, i) => {
      const x = (i % SIDE) + 0.5 - SIDE / 2;
      const y = Math.floor(i / SIDE) + 0.5 - SIDE / 2;
      return 255 * Math.min(Math.max(RADIUS - Math.hypot(x, y) + 0.5, 0), 1);
    });
    return { advance: 28, width: SIDE, height: SIDE, left: 2, top: 22, coverage };
  },
  kerning: (first, second) => (first + second === 'ab' ? -4 : 0),
};

it('bakes the distance to each character’s edge, in cells that never overlap', () => {
  const { data, atlas } = text.bake(discs, 'ab c\n');
  const { width, distanceRange } = data.atlas;

  for (const character of 'abc') {
    const { atlas: cell, plane } = data.glyphs[character]!;
    const [left, top, right, bottom] = cell!;
    expect((right - left) / data.source.emSize).toBeCloseTo(plane![2] - plane![0], 6);
    expect((bottom - top) / data.source.emSize).toBeCloseTo(plane![3] - plane![1], 6);
    let worst = 0;
    for (let y = top; y < bottom; y++) {
      for (let x = left; x < right; x++) {
        const away = Math.hypot(x + 0.5 - (left + right) / 2, y + 0.5 - (top + bottom) / 2);
        const truth = Math.min(Math.max(RADIUS - away, -distanceRange / 2), distanceRange / 2);
        const got = (atlas[(y * width + x) * 4]! / 255 - 0.5) * distanceRange;
        worst = Math.max(worst, Math.abs(got - truth));
      }
    }
    expect(worst, 'texels off the disc’s true distance').toBeLessThan(0.35);
  }
});

it('measures text as the drawer does, and takes any character the font lacks as blank', () => {
  const metrics = text.metrics(text.bake(discs, 'ab ').data);
  const laid = text.typesetter(8).set(metrics, 'ab a?', { em: 40 });
  expect(laid.width).toBeCloseTo(28 - 4 + 28 + 12 + 28 + 20, 4);
  expect(laid.count).toBe(3);
  expect(laid.height).toBe(40);
});
