import { expect, it } from 'vitest';
import { createDam } from '../src/thumbprint/dam.ts';
import { createScene } from '../src/thumbprint/scene.ts';
import { createStory, type Story } from '../src/thumbprint/story.ts';
import { building } from './utils/examples.ts';

const build = building('thumbprint', createScene, { gap: 1 / 30 });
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

it('picks a print up from the lock screen while its water still drains', () => {
  const story = landed();
  story.release();
  run(story, 2.6);
  const { held } = story;
  expect(story).toMatchObject({ phase: 'locked', draining: true, relief: 0 });
  story.press();
  expect(story).toMatchObject({ phase: 'held', held });
  story.update(STEP);
  expect(story.relief).toBeLessThan(0.1);
  expect(run(story, 2.2)).toBeLessThan(0.05);
  expect(story).toMatchObject({ dive: 1, relief: 1 });
});

it('leaves an unlocked country before the next print begins', () => {
  const story = landed();
  story.unlock();
  run(story, 1);
  story.press();
  expect(story.takePress()).toBe(false);
  expect(run(story, 0.3)).toBeLessThan(0.05);
  // Lifting and pressing once more on the way out changes nothing
  story.release();
  story.press();
  expect(story.takePress()).toBe(false);
  expect(run(story, 0.4)).toBeLessThan(0.05);
  run(story, 0.2);
  expect(story.phase).toBe('held');
  expect(story.takePress()).toBe(true);
  expect(story.dive).toBeLessThan(0.1);
});

it('goes home when the finger lifts on the way out, and lets its light run', () => {
  const story = landed();
  story.unlock();
  run(story, 1);
  const { unlocked } = story;
  story.press();
  story.release();
  run(story, 2.1);
  expect(story).toMatchObject({ phase: 'home', hint: 'Welcome home', opened: 1 });
  expect(story.unlocked).toBeGreaterThan(unlocked);
  run(story, 2.2);
  expect(story).toMatchObject({ phase: 'locked', dive: 0, opened: 0, hint: 'Hold to unlock' });
});

it('begins the next print for a finger that stays down, as its own', () => {
  const story = landed();
  story.unlock();
  run(story, 10);
  expect(story).toMatchObject({ phase: 'held', touched: true });
});

it('holds the dam against a stale reading, then breaks it once', () => {
  const dam = createDam();
  dam.update(STEP, 1, 0.5);
  expect(dam).toMatchObject({ gap: 0, watched: 0, pace: 1 });
  let widest = 0;
  for (let held = 2; held < 7; held += STEP) {
    dam.update(STEP, 1, held);
    widest = Math.max(widest, dam.gap);
  }
  expect(widest).toBeGreaterThan(0.2);
  expect(dam).toMatchObject({ gap: 0, watched: 0, shake: 0, pace: 1 });
  dam.reset();
  expect(dam.broken).toBeLessThan(0);
});

it('runs no kernels on the lock screen, and makes nothing new for a second print', async () => {
  const { log, scene, run: play, warmUp, end } = await build();
  await warmUp();
  const dispatched = async (frames: number) => {
    const from = log.events.length;
    await play(frames);
    return log.events.slice(from).filter((event) => event === 'dispatch').length;
  };
  await play(4);
  expect(await dispatched(2)).toBe(0);

  scene.pointing.drag(0.5, 0.5, true);
  expect(await dispatched(2)).toBeGreaterThan(0);
  scene.pointing.drag(0.6, 0.6, false);
  // No water is read back here, so the dam gives way and the print unlocks by their time limits
  await play(760);
  const counts = log.counts();
  await play(760);
  expect(log.counts()).toEqual(counts);
  scene.pointing.end();
  await play(2);
  end();
});
