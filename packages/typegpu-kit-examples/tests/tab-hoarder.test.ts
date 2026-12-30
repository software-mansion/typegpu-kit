import { expect, it } from 'vitest';
import { depth, origin, step, type Point } from '../src/tab-hoarder/plane.ts';
import { createTravel } from '../src/tab-hoarder/travel.ts';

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
