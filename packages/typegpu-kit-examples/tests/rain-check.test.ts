import { expect, it } from 'vitest';
import { createStory } from '../src/rain-check/story.ts';

const TICK = 1 / 60;
const TOLD = { afloat: 0, synced: true, wet: false };

/** A story told tick by tick, with the cues its ticks heard. */
function told() {
  const story = createStory();
  const cues: number[] = [];
  const update = (dt: number) => {
    story.update(dt, TOLD);
    if (dt > 0 && story.now.cue > 0) cues.push(story.now.cue);
  };
  return {
    story,
    cues,
    update,
    until(moment: number) {
      while (story.now.at < moment) update(TICK);
    },
  };
}

it('sinks the stand-up, brings it back, pops the sync and books, and then starts over', () => {
  const { story, cues, update, until } = told();
  until(18.8);
  expect(cues).toEqual([3, 2, 4, 1]);
  for (let i = 0; i < 30; i++) update(TICK);
  expect(story.now.at).toBeLessThan(1);
  expect(story.now.week).toBe(1);
});

it('books the week again for a hand that takes the cloud while the lake drains', () => {
  const { story, cues, update, until } = told();
  until(15);
  cues.length = 0;
  story.hold([0, 0]);
  // A frame too short to tick must not swallow the booking
  update(0);
  update(TICK);
  update(TICK);
  expect(cues).toEqual([1]);
  expect(story.now.week).toBe(1);
});

it('waits with the duck while a hand holds a meeting', () => {
  const { story, cues, update, until } = told();
  until(9.5);
  for (let i = 0; i < 300; i++) {
    story.touch(true);
    update(TICK);
  }
  expect(cues).toEqual([]);
  story.touch();
  until(10.8);
  expect(cues).toEqual([3, 2]);
});
