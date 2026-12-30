import { text } from '@typegpu/kit';
import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { expect, it } from 'vitest';
import { CREATURES } from '../src/word-search/creatures.ts';
import { CELLS, createFigures } from '../src/word-search/figures.ts';
import { layPage, WORDS } from '../src/word-search/layout.ts';
import { CHARACTERS, letterforms } from '../src/word-search/letterforms.ts';
import { createMatching, PRIME } from '../src/word-search/matching.ts';
import { createSheet } from '../src/word-search/sheet.ts';

it('sends each letter to one cell at most, and none of a word still to be found', async () => {
  const root = await gpuRoot();
  const font = text.font(root, text.bake(letterforms, CHARACTERS, { pixelRange: 16 }));
  const figures = createFigures(root, createSheet(root), CREATURES);
  const matching = createMatching(root, font, letterforms, figures);
  const page = layPage(font, 1.6);
  matching.print(
    page,
    WORDS.map((word) => word === 'WHALE'),
    WORDS.indexOf('WHALE'),
  );

  // A whale that rolls, and a cat over it
  for (let i = 0; i < 40; i++) {
    const body = { scale: 4, time: 0, reach: 9, heart: [0, 0] as const };
    figures.poses.write([
      { ...body, origin: [0, 0, 6], roll: i * 0.05, a: [0, 0.2, 0, 0], b: [0, 0, 0, 0] },
      { ...body, origin: [2, 0, 6], roll: 0, a: [0, 0, i * 0.1, 0], b: [0, 0, 0, 0] },
    ]);
    const encoder = root.createCommandEncoder();
    figures.record(encoder, ['WHALE', 'CAT']);
    const pass = encoder.beginComputePass();
    matching.prepare(pass);
    pass.end();
    encoder.submit();
  }

  const posts = await matching.cellOf.read();
  const holders = await matching.letterIn.read();
  const held = posts.flatMap((cell, letter) => (cell > 0 ? [[cell - 1, letter] as const] : []));
  expect(held.length).toBeGreaterThan(800);
  expect(holders.filter((letter) => letter > 0)).toHaveLength(held.length);
  for (const [cell, letter] of held) expect(holders[cell]).toBe(letter + 1);
  const words = new Set(held.map(([, letter]) => page.letters[letter]!.word));
  expect([...words].filter((word) => word > 0)).toEqual([]);
  const own = held.filter(([, letter]) => page.letters[letter]!.word === 0);
  expect(own, 'letters of WHALE in the whale').toHaveLength(5);
  expect(PRIME, 'letters offered, one to each cell').toBeGreaterThanOrEqual(CELLS);
});
