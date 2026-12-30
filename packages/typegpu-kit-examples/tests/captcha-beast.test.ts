import { d } from 'typegpu';
import { describe, expect, it } from 'vitest';
import { BUTTON, CENTRE, createGame, OPENING } from '../src/captcha-beast/game.ts';
import { layOut } from '../src/captcha-beast/layout.ts';

const layout = layOut({ width: 1280, height: 800 }, 22);
const button = [layout.board.button.x, layout.board.button.y] as const;
const eye = d.vec3f(0, 0.25, 5.2);

const at = (square: number) => [(square % 3) - 1, Math.floor(square / 3) - 1] as const;

function start() {
  const game = createGame(
    () => layout,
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

  it('is verified on the button by a tap, once it has landed there', () => {
    const { game, wait, tap } = start();
    wait(0.5);
    tap(...button);
    expect(game.cat).toBe(BUTTON);
    tap(...button);
    expect(game.decided).toBe(false);
    wait(4);
    tap(...button);
    expect(game.decided).toBe(true);
  });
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
