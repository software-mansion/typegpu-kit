import { describe, expect, it } from 'vitest';
import { CALLING, createDial, RIGHT } from '../src/dial-tramp/dial.ts';
import { CALL, FACES, HASH, STAR } from '../src/dial-tramp/layout.ts';
import { CROWD, LANDINGS, LOOP, NUMBERS } from '../src/dial-tramp/story.ts';

/** Dials `digits` and waits until somebody speaks. */
function answers(digits: string): string[] {
  const heard: string[] = [];
  const dial = createDial({
    key() {},
    chord() {},
    ring() {},
    hangUp() {},
    voice: (who) => heard.push(who),
  });
  for (const digit of digits)
    dial.hit(
      FACES.findIndex((face) => face === digit),
      1,
    );
  dial.hit(CALL, 1);
  for (let time = 0; time < CALLING.answer + 0.1; time += 0.05) dial.update(0.05);
  return heard;
}

describe('dial-tramp', () => {
  it("reaches Mum on her number and nobody else's", () => {
    expect(answers(RIGHT)).toEqual(['heart']);
    expect(answers(`12${RIGHT}`)).toEqual(['heart']);
    expect(answers('5550197')).toEqual(['sheep']);
  });

  it('reaches whoever a word in the number spells', () => {
    expect(answers('1222')).toEqual(['sheep']);
    expect(answers('266')).toEqual(['ghost']);
    expect(answers('9996390')).toEqual(['cat']);
    expect(answers('9675')).toEqual(['alien']);
  });

  it('calls nobody without a number, and types neither star nor hash', () => {
    expect(answers('')).toEqual([]);
    expect(answers(`${FACES[STAR]}${FACES[HASH]}`)).toEqual([]);
  });

  it('dials each caller once in the idle loop, first a digit away from Mum', () => {
    const numbers = NUMBERS.map((number) => number.join(''));
    expect(numbers.flatMap(answers)).toEqual(['sheep', 'ghost', 'cat', 'alien']);
    expect([...numbers[0]!].filter((digit, i) => digit !== RIGHT[i])).toHaveLength(1);
  });

  it('answers before the crowd drops in, and hangs up after the loop', () => {
    expect(LANDINGS[6] + CALLING.loud).toBeLessThan(CROWD.first);
    expect(LANDINGS[6] + CALLING.end).toBeGreaterThan(LOOP);
  });
});
