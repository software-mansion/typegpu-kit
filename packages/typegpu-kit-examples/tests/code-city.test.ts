import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { createScene } from '../src/code-city/scene.ts';
import source from '../src/code-city/source.json' with { type: 'json' };
import { building } from './utils/examples.ts';

const build = building('code-city', createScene);
type Scene = Awaited<ReturnType<typeof build>>['scene'];

/** Where the middle of the map is on the test's surface, 0 to 1. */
const MAP = { x: 0.88, y: 0.4 };
/** A click as a page's host reports it: a drag that goes nowhere, with a press inside it. */
const click = ({ pointing }: Scene, x: number, y: number) => {
  pointing.drag(x, y, true);
  pointing.move(x, y);
  pointing.press(x, y);
  pointing.end();
};

it('shows the source the city is raised by', () => {
  const file = readFileSync(new URL('../src/code-city/city.ts', import.meta.url), 'utf8');
  expect(source).toEqual(file.trimEnd().split('\n'));
});

describe('the show', () => {
  it.each([24, 30, 60])('dives and squashes the bug once a loop at %i fps', async (fps) => {
    const { scene, next, warmUp } = await build();
    await warmUp();
    let [dives, squashes] = [0, 0];
    let [deep, alive] = [false, true];
    for (let i = 0; i < 43 * fps; i++) {
      next(1 / fps);
      const { dive } = scene.flight;
      if (!deep && dive === 1) dives++;
      deep = dive === 1 || (deep && dive > 0.5);
      if (alive && !scene.play.state.alive) squashes++;
      alive = scene.play.state.alive;
    }
    expect([dives, squashes]).toEqual([3, 3]);
  });
});

describe('a reader', () => {
  it('dives with a click on the map, and rests on the page after one beside it', async () => {
    const { scene, run, warmUp } = await build();
    await warmUp();
    scene.pointing.move(0.5, 0.5);
    await run(100);
    scene.pointing.move(0.5, 0.5);
    while (scene.flight.dive > 0) {
      scene.pointing.zoom(1.1);
      await run(5);
    }
    click(scene, 0.4, 0.5);
    await run(5);
    expect(scene.flight.goal).toBe(0);
    click(scene, MAP.x, MAP.y);
    expect(scene.flight.goal).toBe(1);
  });

  it('is shown each new slip where it can be seen', async () => {
    const { scene, run, warmUp } = await build();
    await warmUp();
    const { play, flight, pointing } = scene;
    for (let round = 1; round <= 4; round++) {
      while (flight.goal === 0 || flight.dive < 1) {
        if (flight.goal === 0) click(scene, MAP.x, MAP.y);
        await run(1);
      }
      play.tread();
      while (play.state.wrong || flight.dive > 0) {
        pointing.move(0.5, 0.5);
        await run(1);
      }
      expect(play.state.score).toBe(round);
      while (!play.state.wrong) {
        pointing.move(0.5, 0.5);
        await run(1);
      }
      expect(play.state.caret.row).toBe(play.current().row);
      await run(20);
      const line = play.state.caret.row - play.state.scroll;
      expect(line).toBeGreaterThanOrEqual(0);
      expect(line).toBeLessThan(30);
    }
  });
});
