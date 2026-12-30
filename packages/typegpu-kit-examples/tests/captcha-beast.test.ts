import { d } from 'typegpu';
import { describe, expect, it } from 'vitest';
import { createCursor } from '../src/captcha-beast/cursor.ts';
import { createGame, OPENING } from '../src/captcha-beast/game.ts';
import { layOut } from '../src/captcha-beast/layout.ts';
import { createShow } from '../src/captcha-beast/show.ts';
import { BUTTON, CENTRE } from '../src/captcha-beast/squares.ts';

const layout = layOut({ width: 1280, height: 800 }, 22);
const eye = d.vec3f(0, 0.25, 5.2);

const at = (square: number) => [(square % 3) - 1, Math.floor(square / 3) - 1] as const;

function start(on = layout) {
  const game = createGame(
    () => on,
    () => {},
  );
  const wait = (seconds: number) => {
    for (let i = 0; i < seconds * 60; i++) game.update(1 / 60, eye, undefined, false);
  };
  /** Presses as hosts do: a move first. */
  const tap = (x: number, y: number) => {
    game.point(x, y);
    game.press(x, y);
  };
  return { game, wait, tap };
}

describe('captcha beast', () => {
  it('flees a hand, and is caught once every way out is shut', () => {
    const { game, wait, tap } = start();
    wait(0.5);
    game.point(0, 0);
    expect(game.cat).not.toBe(CENTRE);
    wait(3);
    const home = game.cat;
    for (let square = 0; square < 9; square++) if (square !== home) tap(...at(square));
    const cornered = game.words;
    const beside = home % 3 > 0 ? home - 1 : home + 1;
    tap(...at(beside));
    expect(game.words).not.toEqual(cornered);
    tap(...at(beside));
    expect(game.words).toEqual(cornered);
    expect(game.caught).toBe(0);
    tap(...at(home));
    expect(game.caught).toBeGreaterThan(0);
  });

  it('is caught asleep, and wakes for the next round', () => {
    const { game, wait, tap } = start();
    wait(7);
    expect(game.asleep).toBe(true);
    tap(0, 0);
    expect(game.caught).toBeGreaterThan(0);
    wait(1);
    tap(0, 0);
    expect(game.caught).toBe(0);
    expect(game.asleep).toBe(false);
    expect(game.words).toEqual(OPENING);
  });

  it('takes the button before the hand on it can press again', () => {
    for (const on of [layout, layOut({ width: 390, height: 844 }, 22)]) {
      const { game, wait, tap } = start(on);
      const { button } = on.board;
      wait(0.5);
      tap(button.x, button.y);
      expect(game.cat).toBe(BUTTON);
      tap(button.x, button.y);
      expect(game.decided).toBe(false);
      wait(5);
      expect(game.decided).toBe(true);
      expect(game.robot).toBeGreaterThan(0);
      tap(button.x, button.y);
      wait(4);
      expect(game.cat).toBe(CENTRE);
      expect(game.robot).toBe(0);
    }
  });

  it('finds a way to a button under the grid past ticked squares', () => {
    const on = layOut({ width: 390, height: 844 }, 22);
    const { game, tap } = start(on);
    tap(...at(0));
    tap(on.board.button.x, on.board.button.y);
    expect(game.cat).toBe(BUTTON);
  });
});

it('plays the same show in every loop', () => {
  const { game } = start();
  const show = createShow(
    game,
    createCursor(() => layout),
    () => layout,
  );
  const loops: { reach: number; verdict: number }[] = [];
  let [reach, verdict, frames] = [0, -1, 0];
  let decided = false;
  for (let i = 0; i < 60 * 60 && loops.length < 3; i++) {
    show.update(1 / 60);
    game.update(1 / 60, eye, show.look, true);
    // How far the paw gets that it holds out over the gutter
    if (frames >= 0 && frames < 60) reach = Math.min(reach, game.rig.body.legs[2]!.x);
    if (game.decided && !decided) verdict = frames;
    if (decided && !game.decided) {
      loops.push({ reach, verdict });
      [reach, verdict, frames] = [0, -1, -102];
    }
    decided = game.decided;
    frames++;
  }
  expect(loops).toHaveLength(3);
  for (const { reach: far, verdict: when } of loops) {
    expect(far).toBeLessThan(-0.6);
    expect(Math.abs(when - loops[0]!.verdict)).toBeLessThan(6);
  }
});

it('keeps the whole picture on any screen', () => {
  for (const [width, height] of [
    [640, 640],
    [768, 1024],
    [390, 844],
    [2560, 1080],
    [1024, 500],
  ] as const) {
    const { board, headline } = layOut({ width, height }, 48);
    expect(headline.y).toBeGreaterThan(0);
    const low = board.centre.y - (board.button.y - board.button.w) * board.pitch;
    expect(low).toBeLessThan(height);
    const [cols, rows] = [board.cells[0]!, board.cells[1]!];
    expect(cols * board.cell[0]!).toBeGreaterThan(width - board.cell[0]! * 2);
    expect(rows * board.cell[1]!).toBeGreaterThan(height - board.cell[1]! * 2);
  }
});
