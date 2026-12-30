// How the busts behave where pictures can't show it: over a whole round, a tap, and two sneezes

import { describe, expect, test } from 'vitest';
import { CAST } from '../src/avatar-bust/cast.ts';
import { layOut } from '../src/avatar-bust/layout.ts';
import { createLife } from '../src/avatar-bust/life.ts';
import { cursorAt, POKE, ROUND } from '../src/avatar-bust/script.ts';

const DT = 1 / 60;
const SLEEPER = CAST.findIndex(({ aloof }) => aloof);

/** A wall of `width` by `height` that `run` moves on, with chance fixed. */
function wall(width = 1280, height = 800) {
  let seed = 1;
  const random = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const life = createLife(CAST, {}, random);
  const layout = layOut(CAST.length, width, height, 1);
  const run = (seconds: number) => {
    for (let i = 0; i < Math.round(seconds / DT); i++) life.update(DT, layout);
  };
  return { life, layout, run };
}

describe('avatar-bust', () => {
  test.each([
    [1280, 800],
    [390, 844],
    [2400, 300],
  ])('ends a round at %i × %i with every pair of glasses off', (width, height) => {
    const { life, run } = wall(width, height);
    run(ROUND - 2);
    expect(life.members.every(({ shades }) => shades !== undefined)).toBe(true);
    run(2 + DT);
    expect(life.members.every(({ shades }) => shades === undefined)).toBe(true);
  });

  test('leaves the cursor where the next round picks it up, upright', () => {
    const { layout } = wall();
    const [end, start] = [
      { x: 0, y: 0, turn: 1 },
      { x: 0, y: 0, turn: 1 },
    ];
    cursorAt(ROUND, POKE + 0.85, 0, layout, end);
    cursorAt(0, POKE + 0.85, 1, layout, start);
    expect(end.x).toBeCloseTo(start.x);
    expect(end.y).toBeCloseTo(start.y);
    expect([end.turn, start.turn].map(Math.abs)).toEqual([0, 0]);
  });

  test('wakes the sleeper with a tap that leaves at once, and lets him sleep again', () => {
    const { life, layout, run } = wall();
    const { x, y } = layout.spots[SLEEPER]!;
    life.point(x, y);
    life.poke(SLEEPER);
    life.leave();
    run(2.5);
    const sleeper = life.members[SLEEPER]!;
    expect(sleeper.lean).toBeGreaterThan(0.8);
    expect(sleeper.speech).toBe(CAST[SLEEPER]!.greeting);
    run(3);
    expect(sleeper.lean).toBeLessThan(0.05);
    expect(sleeper.mood.lidR).toBeLessThan(-0.5);
  });

  test('has no more than two wish anyone well, however many sneeze', () => {
    const { life, run } = wall();
    life.point(10, 10);
    life.react(2, 'sneeze');
    run(0.4);
    life.react(7, 'sneeze');
    let most = 0;
    for (let i = 0; i < 180; i++) {
      run(DT);
      const wishing = life.members.filter(({ speech }) => speech === 'bless you');
      most = Math.max(most, wishing.length);
    }
    expect(most).toBe(2);
  });
});
