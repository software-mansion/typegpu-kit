// The order's timetable and the hand's part in it, which its pictures cannot show

import { describe, expect, it } from 'vitest';
import { CUES } from '../src/donut-shop/cues.ts';
import { BITES } from '../src/donut-shop/donut.ts';
import { createSprinkles } from '../src/donut-shop/sprinkles.ts';
import { createStory } from '../src/donut-shop/story.ts';

const quiet = { crumbs() {}, splash() {}, sound() {} };
const start = () => createStory(createSprinkles(), quiet);
type Story = ReturnType<typeof start>;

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
});
