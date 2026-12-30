import { expect, it } from 'vitest';
import type { Chat } from '../src/talking-type/chat.ts';
import { createStory } from '../src/talking-type/story.ts';
import { ANSWER, BOX, CURSOR } from '../src/talking-type/things.ts';
import { TOPICS } from '../src/talking-type/words.ts';

const thing = () => ({ goal: [0, 0], half: [100, 20], haste: 0, tuck: 0 });

/** A story over a chat that only notes what it was told, and a clock to run it on. */
const telling = () => {
  const told: string[] = [];
  const things = Array.from({ length: Math.max(ANSWER, BOX, CURSOR) + 1 }, thing);
  const chat = {
    things,
    unit: 1,
    setAnswer: (topic: number) => {
      told.push(`answer ${topic}`);
      return { characters: 900, letters: 730, phrase: [0, 10, 13], leaving: 1.6 };
    },
    write: (question: string) => {
      told.push(`write ${question}`);
      return Array.from(question, (_, k) => k * 8);
    },
    send: (question: string) => told.push(`send ${question}`),
    scroll: () => told.push('scroll'),
    open: () => told.push('open'),
    hide: () => told.push('hide'),
    jump: () => undefined,
  } as unknown as Chat;
  let now = 0;
  let released = 0;
  const story = createStory(chat, 0, () => undefined);
  story.refit(true);
  const run = (seconds: number) => {
    const end = now + seconds;
    while (now < end) {
      now += 1 / 60;
      if (story.update(now)) released++;
    }
  };
  return { story, told, things, run, released: () => released };
};
const [first, second, third] = TOPICS.map(({ question }) => question);

it('lets the first answer go, calls it back untouched and asks the next question', () => {
  const { story, told, things, run, released } = telling();
  run(3.6);
  expect(released()).toBe(1);
  expect(story.out).toBe(true);
  expect(things[ANSWER]!.tuck).toBe(1);
  run(3);
  expect(story.out).toBe(false);
  run(1.5);
  expect(things[ANSWER]!.tuck).toBe(0);
  run(6);
  expect(told).toEqual([
    'answer 0',
    `write ${second}`,
    'scroll',
    `send ${second}`,
    'answer 1',
    'open',
  ]);
  expect(released()).toBe(2);
});

it('keeps the creature out while it is touched, until it is called', () => {
  const { story, run } = telling();
  run(4);
  story.touch();
  run(3);
  expect(story.out).toBe(true);
  story.call();
  run(0.1);
  expect(story.out).toBe(false);
});

it('asks at once while an answer is written, which then stays in its lines', () => {
  const { story, told, run, released } = telling();
  run(0.2);
  story.ask(2);
  run(2);
  expect(released()).toBe(0);
  expect(told).toContain(`send ${third}`);
  expect(story.asked).toBe(2);
  run(2.5);
  expect(released()).toBe(1);
  expect(story.topic).toBe(2);
});

it('types a question again for a page that was resized meanwhile', () => {
  const { story, told, run } = telling();
  run(0.2);
  story.ask(1);
  run(0.6);
  story.refit(false);
  run(3);
  expect(told.filter((said) => said === `write ${second}`)).toHaveLength(2);
  expect(told.filter((said) => said === `send ${second}`)).toHaveLength(1);
  expect(told).not.toContain(`send ${first}`);
  expect(story.topic).toBe(1);
});
