import { expect, it } from 'vitest';
import { createLife } from '../src/last-percent/life.ts';
import { type Cue, createStory, HOME } from '../src/last-percent/story.ts';

const DT = 1 / 60;

/** A story with its cues, run by the second. */
function telling() {
  const cues: Cue[] = [];
  const story = createStory((cue) => cues.push(cue));
  const run = (seconds: number, each?: () => void) => {
    for (let t = 0; t < seconds; t += DT) {
      story.update(DT);
      each?.();
    }
  };
  return { cues, story, run };
}

it('lets go of the terminal once when the plug is held just off it', () => {
  const { cues, story, run } = telling();
  while (!story.plugged) run(DT);
  cues.length = 0;
  story.grabPlug(HOME[0], HOME[1]);
  story.drag(HOME[0] + 0.5, HOME[1], 0);
  run(2);
  expect(cues.filter((cue) => cue === 'pull' || cue === 'clunk')).toEqual(['pull']);
  expect(story.plugged).toBe(false);

  // Out of its reach and back, the terminal takes it again
  story.drag(HOME[0] + 1.2, HOME[1], 0);
  run(0.5);
  story.drag(HOME[0], HOME[1], 0);
  run(1);
  expect(story.plugged).toBe(true);
});

it('holds the charge at 20 while the birds spell it, and only when nobody moves the sun', () => {
  const { story, run } = telling();
  let held = 0;
  while (story.charge > 19) run(DT, () => (held += story.charge === 20 ? DT : 0));
  expect(held).toBeCloseTo(1.6, 1);

  const moved = telling();
  moved.story.grabSun(0.8);
  moved.story.drag(0, 0, 0.1);
  moved.story.drop();
  moved.run(0.5);
  expect(moved.story.charge).toBeLessThan(5);
  expect(moved.story.flight).toBe(-1);
});

it('walks somebody through the whole day without a leap, with the kite up at noon', () => {
  const { story, run } = telling();
  const life = createLife();
  let now = 0;
  let kite = 0;
  let farthest = 0;
  let before: number | undefined;
  run(45, () => {
    now += DT;
    life.update(now, DT, story.charge, story.since);
    kite = Math.max(kite, life.kite);
    const hip = life.joints[0]!;
    if (before !== undefined) farthest = Math.max(farthest, Math.abs(hip - before));
    before = hip;
  });
  expect(kite).toBeGreaterThan(0.8);
  expect(farthest).toBeLessThan(0.2);
});
