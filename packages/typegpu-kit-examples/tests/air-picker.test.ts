import { describe, expect, it } from 'vitest';
import { layoutOf } from '../src/air-picker/layout.ts';
import { createStory } from '../src/air-picker/story.ts';

function played(width = 1280, height = 800) {
  const landed: number[] = [];
  const layout = { ...layoutOf(width, height), stop: [912, 300] as const };
  const story = createStory({
    air: { dust: 1, ozone: 300, altitude: 0 },
    layout: () => layout,
    picked: () => [0, 0, 1],
    left: () => {},
    landed: (slot) => landed.push(slot),
  });
  const run = (seconds: number, rate = 60) => {
    for (let i = 0; i < seconds * rate; i++) story.update(1 / rate);
  };
  /** A place in the field, in units. */
  const at = (u: number, v: number) =>
    [layout.panel[0] + u * layout.panel[2], layout.panel[1] + v * layout.field] as const;
  const greens = () => landed.filter((slot) => slot < 0).length;
  return { story, run, at, landed, greens };
}

describe('air picker', () => {
  it.each([10, 20, 60, 144])('catches the green once in its loop at %i frames a second', (rate) => {
    for (const size of [undefined, [390, 844]] as const) {
      const { story, run, landed } = played(...(size ?? []));
      run(7, rate);
      expect(landed).toEqual([2, -1]);
      expect(story.dot.on).toBe(true);
      expect(story.answered).toBeGreaterThan(0.9);
    }
  });

  it.each([12, 60])('shows the green to a fast swipe, for under two seconds, at %i', (rate) => {
    const { story, run, at } = played();
    story.drag(...at(0.7, 0.2), true);
    story.drag(...at(0.6, 0.95), false);
    let green = 0;
    for (let i = 0; i < 4 * rate; i++) {
      run(1 / rate, rate);
      if (story.green > 0.5) green += 1 / rate;
    }
    expect(green).toBeGreaterThan(1.2);
    expect(green).toBeLessThan(2);
  });

  it('keeps the sun where it is under a tap', () => {
    const { story, run, at, landed } = played();
    const { toU, toV } = story.sun;
    story.drag(...at(0.2, 0.5), true);
    story.end();
    story.press(...at(0.2, 0.5));
    expect(story.sun).toMatchObject({ toU, toV });
    run(1);
    expect(landed).toEqual([2]);
  });

  it.each(['end first', 'press first'])('takes one bead of green from a tap, %s', (order) => {
    const { story, run, at, landed } = played();
    story.drag(...at(0.7, 0.2), true);
    story.drag(...at(0.6, 0.95), false);
    story.end();
    for (let i = 0; i < 300 && story.green < 0.5; i++) run(1 / 60);
    expect(story.green).toBeGreaterThan(0.5);
    story.drag(...at(0.5, 0.6), true);
    if (order === 'end first') story.end();
    // Both hosts send a tap's point first
    story.move(...at(0.5, 0.6));
    story.press(...at(0.5, 0.6));
    if (order === 'press first') story.end();
    run(0.5);
    expect(story).toMatchObject({ chosen: true, morning: false, under: 0 });
    run(1.5);
    expect(landed).toEqual([-1]);
  });

  it('takes no bead at the end of a drag, however short', () => {
    const { story, run, at, landed } = played(390, 844);
    const [x, y] = at(0.5, 0.4);
    story.drag(x, y, true);
    story.drag(x + 10, y, false);
    story.end();
    story.press(x + 10, y);
    run(1);
    expect(landed).toEqual([]);
  });

  it('gives a person their palette back after the hand has played', () => {
    const { story, run, at } = played();
    story.press(...at(0.2, 0.3));
    run(1);
    expect(story.pins.map(({ want }) => want)).toEqual([0, 0, 1, 0, 0]);
    run(7.5);
    expect(story.pins[2]!.want).toBe(0);
    // The hand's own bead is in the air as they come back
    story.move(...at(0.2, 0.3));
    run(1);
    expect(story.pins.map(({ want }) => want)).toEqual([0, 0, 1, 0, 0]);
  });
});
