// Writes into the field: where a character goes, how big it is and what holds it there

import type { Font } from '@typegpu/kit';
import { LIMIT, LIP, type Layout, type Point } from './layout.ts';
import type { Letters } from './letters.ts';
import { SLOPE } from './sheet.ts';
import { KEPT } from './story.ts';

/** How far the field's water stands over its rim as the story opens. */
export const BRIM = 0.015;

export function createPen(font: Font, letters: Letters) {
  /** Where the pen stands after a text, in em. */
  const after = (text: string) => {
    let x = 0;
    for (let i = 0; i < text.length; i++) {
      const glyph = font.glyphOf(text.codePointAt(i)!);
      x += font.advance(glyph) - 0.012;
      if (i > 0) x += font.kerning(font.glyphOf(text.codePointAt(i - 1)!), glyph);
    }
    return x;
  };

  return {
    /**
     * Writes the last character of `text` and returns where, unless it is a space. It drops onto
     * the water, or is `set` and floats there already. The story's, `told` or `set`, know their
     * way. One without room falls small and loose `beside`.
     */
    write(
      { field, dips, stop, size: page }: Layout,
      text: string,
      how?: 'set' | 'told',
      beside: Point = [dips[0]!.x, field.at[1] + field.half[1] * 0.4],
    ): Point | undefined {
      const character = text.at(-1)!;
      const glyph = font.glyphOf(character.codePointAt(0)!);
      const plane = font.data.glyphs[character]?.plane;
      if (!plane || !font.inked(glyph)) return undefined;

      const { em } = field;
      const x = after(text.slice(0, -1)) * em;
      const fits = x < field.half[0] * 2 - 0.09 - em * 0.35;
      const size = fits ? em : em * 0.62;
      const middle: Point = [(plane[0] + plane[2]) / 2, (plane[1] + plane[3]) / 2];
      // The atlas leaves a tenth of an em free around each glyph
      const half: Point = [
        ((plane[2] - plane[0]) / 2 - 0.1) * size,
        ((plane[3] - plane[1]) / 2 - 0.1) * size,
      ];
      const turn = text.length * 2.4;
      const at: Point = fits
        ? [
            field.at[0] - field.half[0] + 0.05 + x + middle[0] * em,
            field.at[1] + em * 0.3 - middle[1] * em,
          ]
        : [beside[0] + Math.cos(turn) * 0.07, beside[1] + Math.sin(turn) * 0.03];
      const afloat = LIP + BRIM - SLOPE * (field.at[1] + field.half[1] - at[1]);

      let held: 'pinned' | 'free' | undefined;
      if (!fits) held = 'free';
      else if (how && text.length <= KEPT) held = 'pinned';
      // The story's full stop ends the engraving, and its other letters leave over the page's foot
      let goal: readonly [number, number, number, number] | undefined;
      if (how && character === '.') goal = [...stop.at, 1, stop.by];
      else if (how) goal = [at[0], page[1] + 0.2, 0.25, at[0]];
      letters.add({
        glyph,
        at,
        em: size,
        half,
        middle,
        z: how === 'set' ? afloat : 0.055,
        set: how === 'set',
        held,
        over: text.length > LIMIT,
        goal,
      });
      return at;
    },
  };
}
