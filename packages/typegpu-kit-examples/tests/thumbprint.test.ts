import { expect, it } from 'vitest';
import { createStory, type Story } from '../src/thumbprint/story.ts';

const STEP = 1 / 60;
/** Runs the story for `seconds`, and returns the farthest the view moved in a step. */
const run = (story: Story, seconds: number) => {
  let most = 0;
  for (let t = 0; t < seconds; t += STEP) {
    const before = story.dive;
    story.update(STEP);
    most = Math.max(most, Math.abs(story.dive - before));
  }
  return most;
};
/** A story held long enough to stand over the land. */
const landed = () => {
  const story = createStory();
  story.press();
  expect(story.takePress()).toBe(true);
  run(story, 3);
  expect(story.dive).toBe(1);
  return story;
};

it('presses by itself, and lets a real finger take the press over', () => {
  const story = createStory();
  run(story, 0.7);
  expect(story).toMatchObject({ phase: 'held', touched: false });
  story.takePress();
  story.press();
  expect(story).toMatchObject({ phase: 'held', touched: true });
  expect(story.takePress()).toBe(false);
  story.release();
  expect(story.phase).toBe('released');
});

it('picks up a print let go too soon, without a jump of the view', () => {
  const story = landed();
  story.release();
  run(story, 1);
  const { dive, held } = story;
  expect(dive).toBeLessThan(1);
  story.press();
  expect(story).toMatchObject({ phase: 'held', dive, held });
  expect(story.takePress()).toBe(false);
  expect(run(story, 2)).toBeLessThan(0.05);
  expect(story.dive).toBe(1);
});

it('leaves an unlocked country before the next print begins', () => {
  const story = landed();
  story.unlock();
  run(story, 1);
  story.press();
  expect(story.takePress()).toBe(false);
  expect(run(story, 0.7)).toBeLessThan(0.05);
  expect(story.takePress()).toBe(false);
  run(story, 0.2);
  expect(story.phase).toBe('held');
  expect(story.takePress()).toBe(true);
  expect(story.dive).toBeLessThan(0.1);
});

it('locks again when the finger lifts on the way out', () => {
  const story = landed();
  story.unlock();
  story.press();
  story.release();
  run(story, 2.2);
  expect(story).toMatchObject({ phase: 'locked', dive: 0 });
});
