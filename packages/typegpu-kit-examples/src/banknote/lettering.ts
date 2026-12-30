// The note's small print, set flat on the paper

import { cameras, text, type Font } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import type { Inks } from './inks.ts';
import type { Placed } from './layout.ts';
import { riseAt } from './paper.ts';

/** The lines, by label. */
const LINES = {
  bank: 0,
  heading: 1,
  unit: 2,
  item: 3,
  amount: 4,
  spend: 5,
  deposit: 6,
  sitter: 7,
} as const;
const LENGTH = 40;

const place = (position: d.v3f, offset: d.v2f, _glyph: text.Placed) => {
  'use gpu';
  const q = position.xy + offset;
  return cameras.current.$.viewProjection * d.vec4f(q, riseAt(q), 1);
};

const shade = (fragment: text.Fragment) => {
  'use gpu';
  const alpha = std.saturate(fragment.distance + 0.5) * fragment.color.w;
  return d.vec4f(fragment.color.xyz * alpha, alpha);
};

const at = (x: number, y: number) => ({ position: d.vec3f(x, y, 0) });

/** The small print: who issued the note, what it is worth, the last entry and the keys. */
export function createLettering(root: TgpuRoot, font: Font) {
  const count = Object.keys(LINES).length;
  const set = text.create(root, font, { capacity: count, length: LENGTH, place, shade });
  let layout: Placed | undefined;
  let entry = { item: '', amount: '' };

  const write = (
    line: keyof typeof LINES,
    words: string,
    em: number,
    tracking = 0.12,
    wide = Infinity,
  ) => {
    const style = { em, baseline: 'middle', tracking } as const;
    const { width } = set.write(LINES[line], words, style);
    if (width > wide) set.write(LINES[line], words, { ...style, em: (em * wide) / width });
  };

  const writeEntry = () => {
    if (!layout) return;
    const wide = layout.dialRadius * 1.26;
    write('item', entry.item, 0.066, 0.06, wide);
    write('amount', entry.amount, 0.078, 0.04, wide);
  };

  return {
    drawing: set.drawing,

    /** Sets every line where `placed` has room for it. */
    arrange(placed: Placed) {
      layout = placed;
      const { dial, dialRadius, numerals, half, oval, spend, deposit } = placed;
      const top = placed.upright ? dial.y + dialRadius + 0.14 : half.y - 0.225;
      write('bank', 'THE BANK OF LOWER PUDDLE', 0.07, 0.13, 1.42);
      write('heading', 'YOU HAVE', 0.042, 0.2);
      write('unit', 'CROAKS', 0.064, 0.32);
      write('spend', 'SPEND', 0.058, 0.16);
      write('deposit', 'DEPOSIT', 0.058, 0.16);
      write('sitter', 'HIS MOISTNESS', 0.05, 0.2, 0.7);
      set.labels.patch({
        [LINES.bank]: at(dial.x, top),
        [LINES.heading]: at(dial.x, dial.y + numerals * 0.88),
        [LINES.unit]: at(dial.x, dial.y - numerals * 0.96),
        [LINES.item]: at(dial.x, dial.y - dialRadius * 0.795),
        [LINES.amount]: at(dial.x, dial.y - dialRadius * 0.965),
        [LINES.spend]: at(spend.x, spend.y),
        [LINES.deposit]: at(deposit.x, deposit.y),
        [LINES.sitter]: at(oval.x, oval.y - oval.w),
      });
      writeEntry();
    },

    /** The last entry in the book. */
    enter(item: string, amount: string) {
      entry = { item, amount };
      writeEntry();
    },

    ink(inks: d.InferInput<typeof Inks> & { first: d.v3f; second: d.v3f; paper: d.v3f }) {
      const first = { color: d.vec4f(inks.first, 1) };
      const second = { color: d.vec4f(inks.second, 1) };
      const paper = { color: d.vec4f(inks.paper, 1) };
      set.labels.patch({
        [LINES.bank]: first,
        [LINES.heading]: first,
        [LINES.unit]: first,
        [LINES.item]: first,
        [LINES.amount]: second,
        [LINES.spend]: paper,
        [LINES.deposit]: paper,
        [LINES.sitter]: first,
      });
    },
  };
}
