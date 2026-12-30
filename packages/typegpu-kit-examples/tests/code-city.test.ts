import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { slipsOf } from '../src/code-city/bug.ts';
import { raise } from '../src/code-city/city.ts';
import { createScene } from '../src/code-city/scene.ts';
import { layOut } from '../src/code-city/layout.ts';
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
    // Until the view no longer leans in on the word
    await run(40);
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
    await run(50);
    expect(await drag(0.02)).toBeGreaterThan(0);
    expect(flight.goal).toBe(0);
    while (flight.dive > 0) await run(1);
    expect(await drag(0.4)).toBeGreaterThan(0.1);
    expect(flight.goal).toBe(1);
  });

  it('puts the word right and finds another bug when diving again before it is home', async () => {
    const { scene, run, warmUp } = await build();
    const { play, flight, pointing } = scene;
    await warmUp();
    await run(1);
    while (play.state.alive) await run(1);
    while (flight.goal === 1) await run(1);
    pointing.press(0.4, 0.5);
    while (flight.dive > 0.05) {
      if (flight.dive > 0.2) expect(play.state.wrong).toBe(true);
      pointing.move(0.5, 0.5);
      await run(1);
    }
    click(scene, MAP.x, MAP.y);
    expect(flight.goal).toBe(1);
    expect(play.state.score).toBe(1);
    await run(1);
    expect(play.state.alive).toBe(true);
    expect(play.current().right).not.toBe('heightOf');
  });

  it('finds a bug in the city it lifts by hand, right after another was put right', async () => {
    const { scene, run, warmUp } = await build();
    const { play, flight, pointing } = scene;
    await warmUp();
    await run(1);
    while (play.state.score === 0) await run(1);
    while (flight.dive > 0) {
      pointing.move(0.5, 0.5);
      await run(1);
    }
    expect(play.state.alive).toBe(false);
    pointing.drag(MAP.x, MAP.y, true);
    pointing.drag(MAP.x - 0.4, MAP.y, false);
    await run(2);
    pointing.end();
    await run(1);
    expect(flight.goal).toBe(1);
    expect(play.state).toMatchObject({ alive: true, wrong: true });
  });

  it.each([5.6, 6.25, 8.5])('keeps the score of a show it only hovers over at %f s', async (at) => {
    const { scene, run, warmUp } = await build();
    await warmUp();
    await run(at / 0.04);
    scene.pointing.move(0.5, 0.5);
    let [deaths, alive] = [0, scene.play.state.alive];
    for (let i = 0; i < 135; i++) {
      await run(1);
      const { state } = scene.play;
      if (state.alive && !alive) expect(state.score).toBe(1);
      if (!state.alive && alive) deaths++;
      alive = state.alive;
    }
    expect(scene.play.state.score).toBe(1);
    expect(deaths).toBeLessThanOrEqual(1);
  });

  it('leaves no slip behind when a word is clicked right while it is typed', async () => {
    const { scene, run, warmUp } = await build();
    const { play, pointing, flight } = scene;
    await warmUp();
    await run(1);
    while (play.state.alive) await run(1);
    pointing.press(0.4, 0.5);
    while (!play.state.wrong || !play.state.alive) {
      pointing.move(0.4, 0.5);
      await run(1);
    }
    expect(flight.dive).toBe(0);
    const { row, column } = play.current();
    // The page fills the test's surface, so its own pixels are the surface's
    const { text, advance, line } = layOut(64, 36, source.length);
    const x = (text[0] + (column + 1) * advance) / 64;
    const y = (text[1] + (row + 0.5 - play.state.scroll) * line) / 36;
    click(scene, x, y);
    expect(play.state.wrong).toBe(false);
    await run(10);
    expect(play.state).toMatchObject({ wrong: false, score: 2, caret: { row } });
  });

  it('reaches the bug in the air, and stays down once it is in the city', async () => {
    const { scene, run, warmUp } = await build();
    const { play, flight } = scene;
    await warmUp();
    await run(1);
    while (flight.dive < 0.6) await run(1);
    const at = play.bugAt(3)!;
    click(scene, at.x / 64, at.y / 36);
    await run(10);
    expect(play.state.alive).toBe(false);
    while (flight.dive < 1) await run(1);
    await run(3);
    expect(flight.dive).toBe(1);
  });

  it('keeps the line it is at on screen when the window changes shape', async () => {
    const { scene, surface, run, warmUp } = await build();
    const { play } = scene;
    await warmUp();
    for (const [width, height] of [
      [39, 84],
      [64, 36],
      [64, 1],
      [1, 64],
      [64, 40],
    ] as const) {
      surface.setSize({ width, height });
      await run(2);
      expect(scene.flight.eye.every(Number.isFinite)).toBe(true);
      const { code, line } = layOut(width, height, source.length);
      const down = play.state.caret.row - play.state.scroll;
      if (height > 30) expect(down).toBeLessThan((code[3] - code[1]) / line);
      expect(down).toBeGreaterThanOrEqual(0);
    }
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
      const at = play.bugAt(3)!;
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
