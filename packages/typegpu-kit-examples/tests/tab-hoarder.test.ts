import { expect, it } from 'vitest';
import { depth, origin, step, type Point } from '../src/tab-hoarder/plane.ts';
import { createScene } from '../src/tab-hoarder/scene.ts';
import { createStory } from '../src/tab-hoarder/story.ts';
import { createTravel } from '../src/tab-hoarder/travel.ts';
import { building } from './utils/examples.ts';

const build = building('tab-hoarder', createScene);

it('comes back to the same page, the right way up, round a corner where eight meet', () => {
  let address = origin();
  for (const way of [0, 2, 1, 3, 0, 2, 1, 3]) address = step(address, way);
  expect([...address]).toEqual([...origin()]);
});

it('keeps the point under the finger, and knows a page again after a long way out and back', () => {
  const travel = createTravel();
  travel.mark('home', travel.pageAt([0, 0]));
  const [from, to]: Point[] = [
    [0.7, 0.2],
    [-0.6, -0.3],
  ];
  travel.mark('held', travel.pageAt(from!));
  const held = travel.pageAt(from!);
  travel.pull(from!, to!);
  const now = travel.pageAt(to!);
  expect([...now.address]).toEqual([...held.address]);
  expect(now.local[0]).toBeCloseTo(held.local[0], 9);
  expect(now.local[1]).toBeCloseTo(held.local[1], 9);

  for (let i = 0; i < 6; i++) travel.pull(from!, to!);
  expect(depth(travel.where('home'))).toBeGreaterThan(8);
  for (let i = 0; i < 7; i++) travel.pull(to!, from!);
  expect(depth(travel.where('home'))).toBeLessThan(1e-3);
  expect([...travel.middle]).toEqual([...origin()]);
});

it('closes the tab in the middle on a click, as hosts send one', async () => {
  const { scene, run } = await build();
  const click = (x: number, y: number) => {
    scene.pointing.drag!(x, y, true);
    scene.pointing.press!(x, y);
    scene.pointing.end!();
  };
  const closed = () => scene.settings.readouts!['tabs closed']!();
  // The page right of the middle one comes to the middle, and the next click closes it
  click(0.86, 0.5);
  await run(150, 1 / 60);
  expect(closed()).toBe(0);
  click(0.68, 0.5);
  await run(2);
  expect(closed()).toBe(1);
});

it('brings the page that plays to the middle on a tap of its pin', () => {
  const travel = createTravel();
  const story = createStory(travel, { speed: () => 1, gap: () => 0.03, onPop: () => {} });
  story.touch();
  story.tapMusic();
  for (let i = 0; i < 3 * 60; i++) story.update(1 / 60);
  expect(depth(travel.where('music'))).toBeLessThan(0.05);
  expect(story.closed).toBe(0);
});

it('finds the music by itself, closes it for two more tabs, and hears it elsewhere', () => {
  const travel = createTravel();
  const story = createStory(travel, { speed: () => 1, gap: () => 0.03, onPop: () => {} });
  const first = [...travel.marked('music')!.address];
  const counts = [story.open];
  for (let i = 0; i < 6 * 60; i++) {
    story.update(1 / 60);
    if (counts.at(-1) !== story.open) counts.push(story.open);
  }
  expect(counts).toEqual([2 ** 32, 2 ** 32 - 1, 2 ** 32, 2 ** 32 + 1]);
  expect([...travel.marked('music')!.address]).not.toEqual(first);
});
