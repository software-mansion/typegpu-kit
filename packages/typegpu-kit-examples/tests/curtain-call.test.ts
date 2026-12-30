import { expect, it } from 'vitest';
import { createDirector } from '../src/curtain-call/director.ts';
import { HOOKS } from '../src/curtain-call/hooks.ts';
import { WIDE } from '../src/curtain-call/layout.ts';
import { LENGTH } from '../src/curtain-call/loop.ts';

/** A director that somebody has taken over from its demo, run at `rate` frames a second. */
const watched = (rate = 60) => {
  const cues: string[] = [];
  const director = createDirector({ cue: (name) => cues.push(name) });
  let time = 0;
  const run = (seconds: number) => {
    for (let i = 0; i < Math.round(seconds * rate); i++) {
      time += 1 / rate;
      director.update(1 / rate, time, WIDE);
    }
  };
  const pull = (seconds: number) => {
    director.hold(0.1, 0, true);
    director.hold(1.3, -0.5, false);
    run(seconds);
    director.release();
  };
  director.turnVolume(WIDE, 0);
  return { cues, director, pull, run, state: director.state };
};

it('opens the curtain while a paused scrubber is held, and drops it when let go', () => {
  const { director, run, state } = watched();
  run(1);
  director.scrub(WIDE, 0.4);
  run(1.5);
  expect(state.playing).toBe(false);
  expect(state.hauled).toBeGreaterThan(0.9);
  expect(state.off.away).toBeLessThan(0.05);
  director.release();
  run(0.5);
  expect(state.hauled).toBeLessThan(0.01);
});

it('tears on where a pull left off, and hangs every hook again', () => {
  const { cues, pull, run, state } = watched();
  pull(0.2);
  const [, some] = state.torn;
  expect(some).toBeGreaterThan(0);
  pull(1);
  expect(state.torn[1]).toBeGreaterThan(some);
  expect(state.torn[0]).toBe(0);
  run(5);
  expect(state.torn).toEqual([0, 0]);
  expect(cues.filter((cue) => cue === 'pop').length).toBe(HOOKS - 4);
});

it('loses its hooks as fast at 30 frames a second as at 120', () => {
  const lost = [30, 120].map((rate) => {
    const { pull, state } = watched(rate);
    pull(0.4);
    return Math.round(state.torn[1] * HOOKS);
  });
  expect(Math.abs(lost[0]! - lost[1]!)).toBeLessThanOrEqual(1);
});

it('tugs the velvet from a hand that peeks for too long', () => {
  const { cues, director, run, state } = watched();
  run(1);
  director.hold(0.1, 0, true);
  director.hold(0.7, 0, false);
  run(1);
  expect(state.off.fright).toBeGreaterThan(0.9);
  expect(state.grip).toBe(1);
  run(1.5);
  expect(state.grip).toBe(0);
  expect(cues).toEqual(expect.arrayContaining(['fright', 'snatch']));
  expect(state.torn).toEqual([0, 0]);
});

it('honks a nose that is out, where a press elsewhere plays', () => {
  const { cues, director, run, state } = watched();
  director.press(WIDE, 0, 0);
  run(1);
  director.press(WIDE, 0, 0);
  run(1.5);
  expect(state.off.poke).toBeGreaterThan(0.8);
  director.press(WIDE, 0, state.off.y);
  expect(cues.at(-1)).toBe('honk');
  expect(state.playing).toBe(false);
  director.press(WIDE, 1, 0.5);
  expect(state.playing).toBe(true);
});

it('repeats its demo the same, and at any frame rate', () => {
  const heard = [30, 60, 120].map((rate) => {
    const cues: string[] = [];
    const director = createDirector({ cue: (name) => cues.push(name) });
    const loops = [];
    for (let i = 0; i < rate * LENGTH * 3; i++) {
      director.update(1 / rate, i / rate, WIDE);
      if ((i + 1) % (rate * LENGTH) === 0) loops.push(cues.splice(0).join(' '));
    }
    const { captions, full, nerds, playing } = director.state;
    expect({ captions, full, nerds, playing }).toEqual({
      captions: true,
      full: false,
      nerds: false,
      playing: false,
    });
    // The first starts as the page opens, with nobody at the curtain yet
    expect(loops[2]).toBe(loops[1]);
    return loops[1];
  });
  expect(heard[1]).toBe(heard[0]);
  expect(heard[2]).toBe(heard[0]);
});

it('plays its demo on under a pointer, and stops it at a press', () => {
  const { director, run, state } = watched();
  run(12);
  expect(director.alone).toBe(true);
  director.hover(WIDE, 0.3, 0.2);
  run(0.1);
  expect(director.alone).toBe(true);
  director.press(WIDE, 0.3, -0.2);
  expect(director.alone).toBe(false);
  expect(state.scrubbing).toBe(false);
});
