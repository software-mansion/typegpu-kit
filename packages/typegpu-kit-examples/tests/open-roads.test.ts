import { gltf } from '@typegpu/kit';
import { describe, expect, it } from 'vitest';
import { placesOf } from '../src/open-roads/cards.ts';
import { roadsOf } from '../src/open-roads/collapse.ts';
import { dealerOf } from '../src/open-roads/hand.ts';
import { rulesOf } from '../src/open-roads/rules.ts';
import { createScene } from '../src/open-roads/scene.ts';
import { MODELS } from '../src/open-roads/tiles.ts';
import { describeExample, readFromDisk, recorded } from './utils/examples.ts';

/** Frames until a map is there and at rest: no count comes back here, so the planner waits twice. */
const RESTS = 600;

/** What traffic records each frame: marking, claiming and driving. */
const TRAFFIC = 3;
/** The ground, what stands on it and the cars each have a list, which takes two kernels. */
const CULLING = 3 * 2;
/**
 * Changing the tiles, easing the ground in two kernels, laying the pieces and listing the decks and
 * two casters.
 */
const CHANGING = 1 + 2 + 1 + 3 * 2;

/** The dispatches and render passes among `events`. */
const countsOf = (events: readonly string[]) => ({
  dispatches: events.filter((event) => event === 'dispatch').length,
  passes: events.filter((event) => event === 'begin-render').length,
});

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

  it('are one of each kind of tile, turned to go on with the roads around', async () => {
    const { parts } = gltf.read(await readFromDisk('open-roads/models/kit.glb'), { parts: MODELS });
    const rules = rulesOf((name) => parts[name].meshes[0]);
    const roads = roadsOf(rules);
    const deal = dealerOf(rules);
    const tileOf = (variant: number) => rules.variants[variant].tile;
    const fitting = (fits: (variant: number) => boolean) => {
      const words = [0, 0];
      rules.variants.forEach((_, variant) => {
        if (fits(variant)) words[variant >>> 5] |= 1 << (variant & 31);
      });
      return { x: words[0], y: words[1] };
    };
    const every = fitting(() => true);
    const corners = fitting((variant) => tileOf(variant) === 'grass-road-corner');

    const all = deal(every, 0, 0);
    expect(new Set(all.map(({ variant }) => tileOf(variant))).size).toBe(all.length);
    expect(all).toHaveLength(new Set(rules.variants.map(({ tile }) => tile)).size);

    // With roads from the north and the east
    const met = deal(every, 3, 0);
    const corner = met.find(({ variant }) => tileOf(variant) === 'grass-road-corner')!;
    expect(roads[corner.variant]).toBe(3);

    const seen = new Set([0, 1, 2, 3, 4].map((turns) => deal(corners, 3, turns)[0].variant));
    expect(seen.size, 'ways to turn a corner').toBe(4);
  });
});

describeExample(
  'open-roads',
  createScene,
  (build) => {
    it('only drives and draws at rest, whatever climate the sliders hold', async () => {
      const { log, scene, next, run } = await build();
      await run(RESTS);
      const resting = countsOf(recorded(log, next));
      expect(resting.dispatches).toBe(TRAFFIC + CULLING);

      Object.assign(scene.settings.values, { towns: 1, water: 1, hills: -1, warmth: 1, woods: 1 });
      scene.settings.write!('hills');
      await run(3);
      expect(countsOf(recorded(log, next))).toEqual(resting);
    });

    it('plans and changes the land while a stroke paints it', async () => {
      const { log, scene, next, run } = await build();
      const { pointing } = scene;
      await run(RESTS);
      const resting = countsOf(recorded(log, next));

      pointing.move!(0.5, 0.5);
      const aiming = countsOf(recorded(log, next));
      expect(aiming.dispatches - resting.dispatches, 'finding the pointer').toBe(1);
      expect(aiming.passes).toBe(resting.passes);

      pointing.drag!(0.5, 0.5, true);
      await run(1);
      expect(countsOf(recorded(log, next)), 'a press that may be a tap').toEqual(aiming);
      pointing.drag!(0.55, 0.5, false);
      await run(3);
      const painting = countsOf(recorded(log, next));
      expect(painting.dispatches - aiming.dispatches).toBeGreaterThan(1 + CHANGING);
      expect(painting.passes - resting.passes, 'the shadow').toBe(1);

      pointing.end!();
      pointing.leave!();
      // The map it was at, and then the one with the end of the stroke
      await run(RESTS * 2);
      expect(countsOf(recorded(log, next))).toEqual(resting);
    });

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

    it('raises a heap where a tap came and went between two frames', async () => {
      const { log, scene, next, run } = await build();
      const { pointing } = scene;
      await run(RESTS);
      const resting = countsOf(recorded(log, next));

      pointing.drag!(0.5, 0.5, true);
      pointing.press!(0.5, 0.5);
      pointing.end!();
      pointing.leave!();
      expect(countsOf(recorded(log, next)).dispatches).toBeGreaterThan(
        resting.dispatches + CHANGING,
      );
      expect(scene.settings.readouts!.planning(), 'nothing to plan yet').toBe('rest');
      await run(RESTS * 2);
      expect(countsOf(recorded(log, next))).toEqual(resting);
    });

    it('lights the lamps once and the headlights every frame at night', async () => {
      const { log, scene, next, run } = await build();
      await run(RESTS);
      const resting = countsOf(recorded(log, next));
      scene.settings.values.night = true;
      await run(120);
      const night = countsOf(recorded(log, next));
      expect(night).toEqual({ ...resting, dispatches: resting.dispatches + 2 });
      scene.settings.values.night = false;
      await run(120);
      expect(countsOf(recorded(log, next))).toEqual(resting);
    });
  },
  {
    options: { size: 32 },
    // The noise's gradients, the land's 10, the solver's 2, the links' 10, the tiles' 2, the replay's
    // answers, the hand's 2, the cards, the ground's 3, the pieces' laying, the traffic's 3 and the lamps' 3;
    // 2 for each of 6 lists; the depth and colour of the tiles, the decks, the water, the land's
    // sides, what stands on it and the cars, and the shadows of 3; the sky, the occlusion's 2, the
    // resolve, the bloom's 3 and the finish
    pipelines: 74,
  },
);
