import { expect, test, vi } from 'vitest';
import { clockOf, GOLD, moodAt, NIGHT, NOON, verdictOf } from '../src/golden-hour/day.ts';
import { createPlay } from '../src/golden-hour/play.ts';
import { viewOf } from '../src/golden-hour/view.ts';

const DT = 1 / 60;
const view = viewOf(1280, 800);

function playing() {
  const events = { shoot: vi.fn(), restart: vi.fn() };
  const play = createPlay(events);
  const pass = (seconds: number) => {
    for (let t = 0; t < seconds; t += DT) play.update(DT, view, 1);
  };
  return { play, events, pass };
}

test('the little sun lies on the real one while it is in the picture', () => {
  for (const [width, height] of [
    [1280, 800],
    [390, 844],
  ] as const) {
    const framed = viewOf(width, height);
    for (const angle of [1, 6, 11, 15]) {
      const sun = framed.sunAt(angle);
      const at = framed.project(sun.x * 1e6, sun.y * 1e6, sun.z * 1e6);
      expect(at.x).toBeCloseTo(framed.rail.x, 0);
      expect(at.y).toBeCloseTo(framed.rail.yOf(angle), 0);
    }
  }
});

test('the rail gives back every angle it shows', () => {
  for (let angle = NIGHT; angle <= NOON; angle += 7) {
    expect(view.rail.angleAt(view.rail.yOf(angle))).toBeCloseTo(angle, 1);
  }
});

test('a drag sets the hour, and time runs on once it is let go', () => {
  const { play, pass } = playing();
  const from = view.rail.yOf(play.angle);
  play.drag(view, view.rail.x, from, true);
  play.drag(view, view.rail.x, view.rail.yOf(8), false);
  pass(2);
  expect(play.angle).toBeCloseTo(8, 1);
  play.end();
  pass(2);
  expect(play.angle).toBeLessThan(GOLD.high - 4);
});

test('time waits while the shutter is held, and letting go takes one picture', () => {
  const { play, events, pass } = playing();
  const { x, y } = view.shutter;
  play.drag(view, x, y, true);
  const { angle } = play;
  pass(4);
  expect(play.angle).toBe(angle);
  expect(play.held).toBeGreaterThan(3.9);
  play.press(view, x, y);
  play.end();
  // As the native host orders them
  play.press(view, x, y);
  expect(events.shoot).toHaveBeenCalledOnce();
});

test('the show comes back by itself, with two pictures and an empty tray', () => {
  const { play, events, pass } = playing();
  play.drag(view, 0, 0, true);
  play.end();
  pass(6.1 + 1.5 + 13.4);
  expect(events.shoot).toHaveBeenCalledTimes(2);
  expect(events.restart).toHaveBeenCalled();
});

test('a print is honest about its light', () => {
  expect(clockOf(NOON)).toBe('12:00');
  expect(clockOf(0)).toBe('18:00');
  expect([70, 30, 5, -2, -9].map(moodAt)).toEqual(['harsh', 'melted', 'gold', 'late', 'asleep']);
  expect(verdictOf(5, true)).toBe('Blinked.');
  expect(verdictOf(5, false)).toBe('Perfect.');
});
