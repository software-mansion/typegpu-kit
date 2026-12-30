import { text } from '@typegpu/kit';
import { expect, it } from 'vitest';
import { createDirector } from '../src/word-search/director.ts';
import type { Ink } from '../src/word-search/ink.ts';
import { layPage, LETTERS, PRINT, spelled, WORDS } from '../src/word-search/layout.ts';
import { CHARACTERS, letterforms } from '../src/word-search/letterforms.ts';
import type { Stage } from '../src/word-search/stage.ts';

const font = text.metrics(text.bake(letterforms, CHARACTERS, { pixelRange: 16 }).data);

it('hides each word once, on a page of any shape', () => {
  const upright = Array.from({ length: 30 }, (_, i) => 0.4 + i * 0.02);
  for (const aspect of [...upright, 1, 1.6, 2.4]) {
    for (const edition of [0, 1, 2, 3]) {
      const page = layPage(font, aspect, edition);
      expect(page.letters.length, 'letters').toBeLessThanOrEqual(LETTERS);
      const { columns, rows } = page.grid;
      const cells: string[] = Array.from({ length: columns * rows }, () => '');
      for (const letter of page.letters.slice(-columns * rows)) {
        const { left, top, pitch } = page.grid;
        const column = Math.floor((letter.x - left) / pitch);
        const row = Math.floor((top - letter.y) / pitch);
        cells[row * columns + column] = CHARACTERS[letter.glyph]!;
      }
      expect(spelled(cells, columns), `${aspect} ${edition}`).toBe(WORDS.length);
      page.words.forEach(({ column, row, dx, dy, length }, i) => {
        const from = page.middleOf(column, row);
        const to = page.middleOf(column + dx * (length - 1), row + dy * (length - 1));
        expect(page.found(to, from)).toBe(i);
      });
    }
  }
});

it('has a letterform for all of its small print', () => {
  expect([...PRINT].filter((character) => !CHARACTERS.includes(character))).toEqual([]);
});

it('keeps every letter from one edition to the next', () => {
  const [first, second] = [0, 1].map((edition) =>
    layPage(font, 1.6, edition).letters.map((each) => each.glyph),
  );
  expect(second).toEqual(first);
});

/** A director with a page to solve and nothing to draw on. */
function directed() {
  let edition = 0;
  const heard: string[] = [];
  const goal = { x: 0, y: 0, near: 0, atX: 0, atY: 0 };
  const director = createDirector({
    stage: { goal, knock() {}, cut() {} } as unknown as Stage,
    ink: { trace() {}, show() {}, flush() {} } as unknown as Ink,
    shuffle: () => layPage(font, 1.6, ++edition),
    release() {},
    ring() {},
    burst() {},
    sound: (name) => heard.push(name),
  });
  const page = layPage(font, 1.6);
  director.lay(page);
  director.begin();
  const run = (seconds: number) => {
    for (let i = 0; i < seconds * 60; i++) director.update(1 / 60);
  };
  const stroke = (word: number) => {
    const { column, row, dx, dy, length } = page.words[word]!;
    // Backwards, and not quite on the letters
    const [x, y] = page.middleOf(column + dx * (length - 1), row + dy * (length - 1));
    director.draw(x + 0.1, y - 0.1, true);
    const [endX, endY] = page.middleOf(column, row);
    director.draw(endX - 0.1, endY, false);
    return director.lift();
  };
  return { director, goal, page, run, stroke, heard, editions: () => edition };
}

it('solves the puzzle by itself, then sets another', () => {
  const { director, run, editions } = directed();
  run(1);
  expect(director.found).toEqual([true, false, false, false, false]);
  for (let i = 0; i < 60 && editions() === 0; i++) {
    run(1);
    expect(director.troupe.bodies.every((body) => body.origin.every(Number.isFinite))).toBe(true);
  }
  expect(editions()).toBe(1);
  expect(director.found).toEqual([false, false, false, false, false]);
});

it('gives the pen up to a visitor, and waits for them', () => {
  const { director, run, stroke } = directed();
  run(1);
  expect(stroke(3)).toBe(true);
  expect(stroke(3), 'found already').toBe(false);
  expect(director.troupe.shown).toEqual(['WHALE', 'UMBRELLA']);
  director.leave();
  run(8);
  expect(director.found).toEqual([true, false, false, true, false]);
  run(4);
  expect(director.found[1]).toBe(true);
});

it('solves on under a pointer left on the page', () => {
  const { director, run, editions } = directed();
  director.hover(0, 0);
  run(50);
  expect(editions()).toBeGreaterThan(0);
});

it('finds a word in a loop drawn round it', () => {
  const { director, page, run } = directed();
  director.hover(0, 0);
  const [x, y] = page.middleOf(page.words[2]!.column, page.words[2]!.row);
  const long = page.grid.pitch * (page.words[2]!.length - 1);
  for (let i = 0; i <= 24; i++) {
    const angle = (i / 24) * Math.PI * 2;
    const at = [x + Math.sin(angle) * 0.3, y - long / 2 + Math.cos(angle) * (long / 2 + 0.3)];
    director.draw(at[0]!, at[1]!, i === 0);
    run(1 / 60);
  }
  expect(director.lift()).toBe(true);
  expect(director.found).toEqual([false, false, true, false, false]);
});

it('waits as long as a stroke is held', () => {
  const { director, run } = directed();
  director.draw(0, 0, true);
  run(20);
  expect(director.found.some(Boolean)).toBe(false);
});

it('drops the cues of an act that is cut short', () => {
  const { run, stroke, heard } = directed();
  stroke(2);
  run(1);
  heard.length = 0;
  stroke(4);
  run(1 / 30);
  expect(heard.filter((name) => name === 'tick')).toEqual([]);
});

it('keeps a whale that is up for the umbrella found after it', () => {
  const { director, run, stroke } = directed();
  run(2);
  expect(director.troupe.shown[0]).toBe('WHALE');
  stroke(3);
  run(3);
  expect(director.troupe.shown).toEqual(['WHALE', 'UMBRELLA']);
  expect(director.troupe.lead?.body).toBe(director.troupe.bodyOf(3));
});

it('films the word a visitor found once they let go', () => {
  const { director, goal, page, run, stroke } = directed();
  stroke(1);
  director.leave();
  run(0.1);
  const { column, row } = page.words[1]!;
  const [x, y] = page.middleOf(column, row);
  expect(goal.near).toBeGreaterThan(0.2);
  expect([Math.sign(goal.atX), Math.sign(goal.atY)]).toEqual([Math.sign(x), Math.sign(y)]);
});
