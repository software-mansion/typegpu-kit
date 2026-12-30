// The headline, told word by word: a small line over one huge word

import { text, type Font } from '@typegpu/kit';
import { d, type TgpuRoot } from 'typegpu';
import { INK, PAPER } from './colors.ts';
import { OPENING, type Game } from './game.ts';
import type { Layout } from './layout.ts';

/** Seconds from one word to the next. */
const PACE = 0.07;
/** The small line's size, and the most of the huge word's, in ems of the headline. */
const SMALL = 0.62;
const HUGE = 2.7;

const SMALL_LINE = 0;
const HUGE_LINE = 1;
const LABEL = 2;

const color = (c: d.v3f) => [c.x, c.y, c.z, 1] as const;

export function createWords(root: TgpuRoot, font: Font) {
  const set = text.create(root, font, { capacity: 3, length: 48, place: text.screen });
  set.labels.patch({
    [SMALL_LINE]: { color: color(INK) },
    [HUGE_LINE]: { color: color(INK) },
    [LABEL]: { color: color(PAPER) },
  });
  /** The line on show, how many of its words are there, and seconds left over for the next. */
  let said: Game['words'] = OPENING;
  let shown = 99;
  let left = 0;
  let laid: Layout | undefined;
  let labelled = '';
  let sunk = -1;
  const typesetter = text.typesetter(48);

  return {
    drawing: set.drawing,

    update(
      dt: number,
      layout: Layout,
      { words, pushed, verified, decided }: Pick<Game, 'words' | 'pushed' | 'verified' | 'decided'>,
    ) {
      const { board, headline } = layout;
      const { em } = headline;
      const wide = Math.min(
        board.size[0]! / board.ratio,
        (board.button.z * 2 * board.pitch) / board.ratio,
      );
      left += dt;
      let changed = laid !== layout;
      laid = layout;
      if (said !== words) {
        said = words;
        shown = 0;
        // A verdict is there at once
        left = decided ? 1 : PACE;
      }
      const parts = words[0].split(' ');
      while (shown <= parts.length && left >= PACE) {
        left -= PACE;
        shown++;
        changed = true;
      }
      const label = verified > 0.5 ? 'Human' : 'Verify';
      if (label !== labelled) changed = true;
      labelled = label;
      const size = board.label * board.pitch;
      if (changed) {
        const small = em * SMALL;
        const at = headline;
        // Room for the lines of the whole phrase, so nothing jumps while it is typed
        typesetter.set(font, words[0], { em: small, align: 'left', wrap: wide, tracking: -0.02 });
        const lines = typesetter.lines;
        typesetter.set(font, words[1], { em: 1, align: 'left', tracking: -0.05 });
        const huge = Math.min(em * HUGE, wide / Math.max(typesetter.width, 0.1));
        set.write(SMALL_LINE, parts.slice(0, shown).join(' '), {
          em: small,
          align: 'left',
          baseline: 'cap',
          wrap: wide,
          tracking: -0.02,
          leading: 1.06,
        });
        set.write(HUGE_LINE, shown > parts.length ? words[1] : '', {
          em: huge,
          align: 'left',
          baseline: 'cap',
          tracking: -0.05,
        });
        const below = (lines * 1.06 * small + small * 0.16) * board.ratio;
        set.write(LABEL, label, { em: size / board.ratio, baseline: 'cap', tracking: -0.01 });
        set.labels.patch({
          [SMALL_LINE]: { position: [at.x, at.y, 0] },
          [HUGE_LINE]: { position: [at.x - huge * 0.04 * board.ratio, at.y + below, 0] },
        });
      }
      if (!changed && Math.abs(pushed - sunk) < 1e-3) return;
      sunk = pushed;
      set.labels.patch({
        [LABEL]: {
          position: [
            board.centre.x + board.button.x * board.pitch,
            board.centre.y -
              board.button.y * board.pitch -
              size * 0.364 +
              pushed * 0.085 * board.pitch,
            0,
          ],
        },
      });
    },
  };
}
