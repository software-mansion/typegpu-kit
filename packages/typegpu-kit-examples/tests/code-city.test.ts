import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { slipsOf } from '../src/code-city/bug.ts';
import { raise } from '../src/code-city/city.ts';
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

it('finds its slips, each two letters that changed places, and a street for the train', () => {
  const slips = slipsOf(raise(source));
  expect(slips.map(({ odd }) => odd.length)).toEqual([2, 2, 2]);
  expect(source.findIndex((line, row) => line === '' && row > 26)).toBeGreaterThan(0);
});

describe('the show', () => {
  it.each([24, 30, 60])('dives and squashes the bug once a loop at %i fps', async (fps) => {
    const { scene, next, warmUp } = await build();
    await warmUp();
    let [dives, squashes] = [0, 0];
    let [deep, alive] = [false, true];
    for (let i = 0; i < 37 * fps; i++) {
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

  it('lifts the city by dragging the map, and drops it again after a short drag', async () => {
    const { scene, run, warmUp } = await build();
    const { flight, pointing } = scene;
    await warmUp();
    const drag = async (across: number) => {
      pointing.drag(MAP.x, MAP.y, true);
      pointing.drag(MAP.x - across, MAP.y, false);
      await run(2);
      const lifted = flight.dive;
      pointing.end();
      await run(2);
      return lifted;
    };
    pointing.press(0.4, 0.5);
    await run(1);
    expect(await drag(0.02)).toBeGreaterThan(0);
    expect(flight.goal).toBe(0);
    while (flight.dive > 0) await run(1);
    expect(await drag(0.4)).toBeGreaterThan(0.1);
    expect(flight.goal).toBe(1);
  });

  it('puts the word right at once when diving again before it is home', async () => {
    const { scene, run, warmUp } = await build();
    const { play, flight, pointing } = scene;
    await warmUp();
    await run(1);
    while (play.state.alive) await run(1);
    while (flight.goal === 1) await run(1);
    pointing.press(0.4, 0.5);
    while (flight.dive > 0.05) {
      pointing.move(0.5, 0.5);
      await run(1);
    }
    expect(play.state.wrong).toBe(false);
    click(scene, MAP.x, MAP.y);
    expect(flight.goal).toBe(1);
  });

  it('is shown each new slip where it can be seen', async () => {
    const { scene, run, warmUp } = await build();
    await warmUp();
    const { play, flight, pointing } = scene;
    for (let round = 1; round <= 4; round++) {
      while (flight.goal === 0 || flight.dive < 1) {
        // Low on the map, to come down facing the bug
        if (flight.goal === 0) click(scene, MAP.x, 0.6);
        await run(1);
      }
      expect(play.state.alive).toBe(true);
      const at = play.bugAt(3);
      click(scene, at.x / 64, at.y / 36);
      await run(12);
      expect(play.state.alive).toBe(false);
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
