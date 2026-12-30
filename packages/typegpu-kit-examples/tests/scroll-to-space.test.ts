import { expect, test, vi } from 'vitest';
import { STOPS, TALL } from '../src/scroll-to-space/page.ts';
import { thumbOn } from '../src/scroll-to-space/panes.ts';
import { createRide, PATIENCE } from '../src/scroll-to-space/ride.ts';

const DT = 1 / 60;

function riding() {
  const events = {
    climb: vi.fn(),
    accept: vi.fn(),
    float: vi.fn(),
    splash: vi.fn(),
    bump: vi.fn(),
  };
  const ride = createRide(events);
  const pass = (seconds: number) => {
    for (let t = 0; t < seconds; t += DT) ride.update(DT);
  };
  /** Holds the page and drags it to `at`. */
  const drag = (at: number) => {
    ride.touch();
    ride.hold();
    ride.move(at);
    pass(1);
  };
  return { ride, events, pass, drag };
}

test('back to top climbs to the header and stays there', () => {
  const { ride, pass } = riding();
  ride.climb();
  pass(13);
  expect(ride.mode).toBe('top');
  expect(ride.at).toBe(TALL);
});

test('a page let go in orbit drifts up to its header', () => {
  const { ride, events, pass, drag } = riding();
  drag(TALL - 0.4);
  ride.release();
  pass(4);
  expect(ride.mode).toBe('top');
  expect(events.splash).not.toHaveBeenCalled();
});

test('a page let go in the air falls faster and faster, into the milk', () => {
  const { ride, events, pass, drag } = riding();
  drag(8);
  expect(ride.at).toBeCloseTo(8, 3);
  ride.release();
  pass(1);
  const early = ride.speed;
  pass(1);
  expect(ride.speed).toBeLessThan(early);
  pass(3);
  expect(ride.mode).toBe('splash');
  expect(events.splash).toHaveBeenCalledOnce();
  ride.settle(1);
  expect(ride).toMatchObject({ mode: 'rest', at: 0, falling: -1 });
});

test('a page let go over the roofs bumps on the street', () => {
  const { ride, events, pass, drag } = riding();
  drag(1.5);
  ride.release();
  pass(5);
  expect(events.bump).toHaveBeenCalled();
  expect(events.splash).not.toHaveBeenCalled();
  expect(ride.mode).toBe('rest');
});

test('a hand stops a fall, and the show waits for the hand to go', () => {
  const { ride, pass, drag } = riding();
  drag(9);
  ride.release();
  pass(1.5);
  const at = ride.at;
  ride.touch();
  ride.hold();
  pass(PATIENCE + 1);
  expect(ride.at).toBeCloseTo(at, 3);
  expect(ride.playing).toBe(false);
  ride.release();
  pass(PATIENCE);
  expect(ride.playing).toBe(true);
});

test('a thumb let go does not throw the page', () => {
  const { ride, pass } = riding();
  ride.touch();
  ride.hold();
  ride.move(8);
  pass(0.1);
  const at = ride.at;
  ride.release(false);
  pass(0.3);
  expect(ride.at).toBeCloseTo(at, 3);
});

test('accepting the cookie falls from the header into the milk, slowly past the frog', () => {
  const { ride, events, pass } = riding();
  ride.climb();
  pass(13);
  ride.accept();
  let longest = 0;
  for (let t = 0; t < 8 && ride.mode !== 'splash'; t += DT) {
    const before = ride.at;
    ride.update(DT);
    if (Math.abs(ride.at - STOPS.frog) < 0.5) longest += DT;
    expect(ride.at).toBeLessThanOrEqual(before);
  }
  expect(events.splash).toHaveBeenCalledOnce();
  expect(ride.from).toBe(TALL);
  expect(ride.landing).toBe(1);
  expect(longest).toBeGreaterThan(0.5);
});

test('a finger holds the thumb where it took it', () => {
  const thumb = thumbOn(800);
  const y = thumb.middle(8) + 30;
  const grip = thumb.grip(y, 8);
  expect(thumb.scrolled(y, grip)).toBeCloseTo(8, 6);
  expect(thumb.scrolled(thumb.middle(3) + 30, grip)).toBeCloseTo(3, 6);
  // Beside the thumb the page goes to the finger
  expect(thumb.grip(thumb.middle(8) + 200, 8)).toBe(0);
});
