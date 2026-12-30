import { text } from '@typegpu/kit';
import { expect, it } from 'vitest';
import { layPage, LETTERS, spelled, WORDS } from '../src/word-search/layout.ts';
import { CHARACTERS, letterforms } from '../src/word-search/letterforms.ts';

const font = text.metrics(text.bake(letterforms, CHARACTERS, { pixelRange: 16 }).data);

it('hides each word once, on a page of any shape', () => {
  for (const aspect of [0.4, 0.46, 0.56, 0.75, 0.99, 1, 1.33, 1.6, 2.4]) {
    for (const edition of [0, 1, 2, 3]) {
      const page = layPage(font, aspect, edition);
      expect(page.letters.length, 'letters').toBeLessThanOrEqual(LETTERS);
      const { columns, rows } = page.grid;
      const cells: string[] = Array.from({ length: columns * rows }, () => '');
      for (const letter of page.letters.slice(-columns * rows)) {
        const [column, row] = page.cellAt(letter.x, letter.y);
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

it('keeps every letter from one edition to the next', () => {
  const [first, second] = [0, 1].map((edition) =>
    layPage(font, 1.6, edition).letters.map((each) => each.glyph),
  );
  expect(second).toEqual(first);
});
