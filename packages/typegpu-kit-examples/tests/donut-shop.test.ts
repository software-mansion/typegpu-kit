// The order's timetable and the hand's part in it, which its pictures cannot show

import { describe, expect, it } from 'vitest';
import { CUES } from '../src/donut-shop/cues.ts';
import { BITES } from '../src/donut-shop/donut.ts';
import { createHand } from '../src/donut-shop/hand.ts';
import { createSprinkles } from '../src/donut-shop/sprinkles.ts';
import { createStory, type Story } from '../src/donut-shop/story.ts';
import { toOwn } from '../src/donut-shop/torus.ts';

const quiet = { crumbs() {}, splash() {}, sound() {} };
const start = (sprinkles = createSprinkles()) => createStory(sprinkles, quiet);

const run = (story: Story, seconds: number, dt = 1 / 60) => {
  for (let k = 0; k < Math.round(seconds / dt); k++) story.update(dt);
};

describe('donut-shop', () => {
  it.each([30, 60, 144])('loops in the same time at %i frames a second', (rate) => {
    const story = start();
    run(story, CUES.end * 3, 1 / rate);
    const late = story.state.seconds;
    expect(Math.min(late, CUES.end - late)).toBeLessThan(1.5 / rate);
  });

  it('delivers a crumb that no bite has taken', () => {
    const story = start();
    for (let loop = 0; loop < 8; loop++) {
      run(story, CUES.open + 0.2 - story.state.seconds);
      expect(story.state.left[3]).toBeLessThan(1);
      expect(story.bites).toHaveLength(0);
      run(story, CUES.end - story.state.seconds);
    }
  });

  it('waits for a hand that rests, and goes on when it is gone', () => {
    const story = start();
    run(story, 1);
    story.pour([0.9, 0.5, 0]);
    for (let k = 0; k < 600; k++) {
      story.hold();
      story.update(1 / 60);
    }
    expect(story.state.stream).toBeGreaterThan(0);
    expect(story.state.box.shown).toBe(false);
    story.pour(undefined);
    run(story, 6.5);
    expect(story.state.box.shown).toBe(true);
  });

  it('takes no more bites than there is donut', () => {
    const story = start();
    run(story, 2);
    for (let k = 0; k < BITES + 3; k++) story.bite([Math.cos(k), 0.4, Math.sin(k)]);
    expect(story.bites).toHaveLength(BITES);
    const [first] = story.bites;
    story.bite([1, 0.4, 0]);
    expect(story.bites[0]).toBe(first);
  });

  it('stops sending the stream once the order is sent', () => {
    const story = start();
    run(story, 2);
    story.pour([0.9, 0.5, 0]);
    story.send();
    run(story, 0.1);
    expect(story.state.stream).toBe(0);
  });

  it('knocks off the sprinkles of the part a bite takes', () => {
    const sprinkles = createSprinkles();
    const story = start(sprinkles);
    run(story, 3);
    for (let k = 0; k < 90; k++) sprinkles.drop(Math.cos(k), 1.2, Math.sin(k));
    for (let k = 0; k < 60; k++) sprinkles.step(1 / 60, story.state.pose, story.eaten);

    /** Where they are, in the donut's space. */
    const places = () => {
      const found: number[][] = [];
      const balls = {
        add: (middle: ArrayLike<number>) => found.push(toOwn(story.state.pose, middle)),
      };
      sprinkles.place({ balls } as never, story.state.pose);
      return found as [number, number, number][];
    };
    const before = places().length;
    expect(before).toBeGreaterThan(60);
    story.bite([0.4, 0.5, 1]);
    expect(places().length).toBeLessThan(before);
    expect(places().some(story.eaten)).toBe(false);
  });
});

const angleOf = ({ state }: Story) => {
  const [, y, , w] = state.pose.turn;
  return 2 * Math.atan2(y!, w!);
};

type Hand = ReturnType<typeof createHand>;

describe("the hand on the donut shop's order", () => {
  const at: [number, number, number] = [0.9, 0.5, 0];
  /** The donut fills the right half of the screen. */
  const reach = (story: Story) =>
    createHand(story, {
      under: (x) => (x > 0.5 ? at : undefined),
      beside: () => [0, 0, 0],
      middle: () => ({ x: 0.75, y: 0.5 }),
      touched() {},
    });

  /** A tap, in the order each host sends it, held for a few frames. */
  const taps = {
    web({ pointing }: Hand, hold: () => void) {
      pointing.drag!(0.8, 0.5, true);
      hold();
      pointing.move!(0.8, 0.5);
      pointing.press!(0.8, 0.5);
      pointing.end!();
    },
    native({ pointing }: Hand, hold: () => void) {
      pointing.drag!(0.8, 0.5, true);
      hold();
      pointing.end!();
      pointing.move!(0.8, 0.5);
      pointing.press!(0.8, 0.5);
    },
  };

  describe.each(['web', 'native'] as const)('tapping as the %s host does', (host) => {
    const tap = (story: Story) => {
      const hand = reach(story);
      let poured = 0;
      taps[host](hand, () => {
        for (let k = 0; k < 6; k++) {
          hand.update(1 / 60);
          story.update(1 / 60);
          poured += story.state.rate;
        }
      });
      return poured;
    };

    it('brings sprinkles, not a bite, on the delivery', () => {
      const story = start();
      run(story, CUES.eating + 0.2);
      tap(story);
      expect(story.bites).toHaveLength(0);
      expect(story.away).toBe(false);
    });

    it('bites the donut, and pours nothing on it', () => {
      const story = start();
      run(story, CUES.sprinkles);
      expect(tap(story)).toBe(0);
      expect(story.bites).toHaveLength(1);
    });
  });

  it('says that a sent order is boxed at once', () => {
    const story = start();
    run(story, 2);
    story.bite(at);
    story.send();
    story.update(1 / 60);
    expect(story.state.says.title).toContain('Boxed');
  });

  it('turns the donut as far as the drag, once', () => {
    const story = start();
    const hand = reach(story);
    run(story, 3);
    hand.pointing.drag!(0.1, 0.5, true);
    hand.update(1 / 60);
    story.update(1 / 60);
    const before = angleOf(story);
    hand.pointing.drag!(0.2, 0.5, false);
    hand.update(1 / 60);
    story.update(1 / 60);
    expect(angleOf(story) - before).toBeCloseTo(0.5, 1);
  });

  it('lets a sent order go, though the drag goes on', () => {
    const story = start();
    const hand = reach(story);
    run(story, 2);
    hand.pointing.drag!(0.1, 0.5, true);
    hand.pointing.drag!(0.2, 0.5, false);
    hand.send();
    hand.pointing.drag!(0.3, 0.5, false);
    hand.update(1 / 60);
    run(story, 0.3);
    expect(story.away).toBe(true);
    expect(story.state.box.shown).toBe(true);
  });
});
