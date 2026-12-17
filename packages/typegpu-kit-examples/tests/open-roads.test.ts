import { describe, expect, it } from 'vitest';
import { placesOf } from '../src/open-roads/cards.ts';
import { deal, KINDS } from '../src/open-roads/hand.ts';
import { DRY_COUNT, VARIANTS } from '../src/open-roads/rules.ts';
import { createScene } from '../src/open-roads/scene.ts';
import { describeExample } from './utils/examples.ts';

const tileOf = (variant: number) => VARIANTS[variant].tile;
const fitting = (fits: (variant: number) => boolean) => {
  let mask = 0;
  for (let variant = 0; variant < DRY_COUNT; variant++) {
    if (fits(variant)) mask |= 1 << variant;
  }
  return mask;
};

describe('the cards over a heap', () => {
  const deck = { x: 0.1, top: 0, foot: -0.1, back: 0.2, front: -0.3, tile: 0.09, far: 20 };

  it.each([0.46, 1, 1.6, 2.4])(
    'fit beside each other in a view %d times as wide as high',
    (aspect) => {
      for (const count of [2, 5, 7]) {
        for (const up of [-0.8, 0, 0.8]) {
          const { top, foot, back, front } = deck;
          const there = { top: top + up, foot: foot + up, back: back + up, front: front + up };
          const places = placesOf(count, aspect, { ...deck, ...there });
          expect(places).toHaveLength(count);
          for (const [nth, { x, y, wide }] of places.entries()) {
            expect(Math.abs(x) + wide / 2, 'the sides').toBeLessThanOrEqual(aspect);
            expect(Math.abs(y) + wide / 2, 'the top and bottom').toBeLessThanOrEqual(1);
            for (const other of places.slice(nth + 1)) {
              const away = Math.max(Math.abs(x - other.x), Math.abs(y - other.y));
              expect(away, 'two cards').toBeGreaterThan(wide * 0.8);
            }
          }
        }
      }
    },
  );

  it('lie over the heap, or under it at the top of the view', () => {
    for (const { y, wide } of placesOf(2, 1.6, deck)) {
      expect(y - wide / 2).toBeGreaterThan(deck.back - wide);
    }
    const high = { ...deck, top: 0.8, foot: 0.7, back: 0.95, front: 0.5 };
    for (const { y } of placesOf(2, 1.6, high)) expect(y).toBeLessThan(high.front);
  });

  it('are one of each kind of tile, turned to go on with the roads around', () => {
    const every = fitting(() => true);
    const corners = fitting((variant) => tileOf(variant) === 'grass-road-corner');

    const all = deal(every, 0, 0, 0);
    expect(new Set(all.map(({ variant }) => tileOf(variant))).size).toBe(all.length);
    expect(all).toHaveLength(KINDS.filter(({ first }) => first < DRY_COUNT).length);

    // With roads from the north and the east
    const met = deal(every, 0, 3, 0);
    const corner = met.find(({ variant }) => tileOf(variant) === 'grass-road-corner')!;
    expect(VARIANTS[corner.variant].roads).toBe(3);

    const seen = new Set([0, 1, 2, 3, 4].map((turns) => deal(corners, 0, 3, turns)[0].variant));
    expect(seen.size, 'ways to turn a corner').toBe(4);
  });
});

describeExample(
  'open-roads',
  createScene,
  {
    options: { size: 32 },
    // The noise's gradients, the land's 8, the solver's 2, the links' 8, the tiles' 2,
    // the hand's 2, the cards, the ground's 3, the pieces' laying, the traffic's 2 and the lamps' 3;
    // 2 for each of 6 lists; the depth and colour of the tiles, the decks, the water, the land's
    // sides, what stands on it and the cars, and the shadows of 3; the sky, the occlusion's 2, the
    // resolve, the bloom's 3 and the finish
    pipelines: 68,
  },
  (build) => {
    it('takes a climate by name, and calls it your own once a slider moves', async () => {
      const { scene } = await build();
      const { values, write } = scene.settings;
      expect(values).toMatchObject({ paint: 'auto', hills: 0, towns: 0 });
      values.paint = 'desert';
      write!('paint');
      expect(values).toMatchObject({ paint: 'desert', warmth: 1 });
      values.warmth = 0.5;
      write!('warmth');
      expect(values).toMatchObject({ paint: 'as set below', warmth: 0.5 });
      scene.ui.paints.town.press();
      expect(values).toMatchObject({ paint: 'town', towns: 1, warmth: 0 });
    });

    it('zooms in on what is under the pointer, and out to the middle', async () => {
      const { scene, run } = await build();
      const { goal } = scene.view;
      const whole = goal.distance;
      scene.pointing.move!(0.8, 0.5);
      await run(1);
      goal.distance = whole / 2;
      await run(1);
      const [x, , z] = goal.target;
      expect(Math.hypot(x, z)).toBeGreaterThan(1);
      goal.distance = whole;
      await run(1);
      expect(Math.hypot(goal.target[0], goal.target[2])).toBeLessThan(1e-6);
    });
  },
);
