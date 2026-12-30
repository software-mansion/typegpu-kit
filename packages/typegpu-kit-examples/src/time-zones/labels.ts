// Every word on the page, in the kit's font. A label is laid out again only when it changes

import { text, type Scope } from '@typegpu/kit';
import { CAST } from './cast.ts';
import { INK, PAPER, type Tint } from './palette.ts';
import type { Stage } from './stage.ts';

type Color = readonly [...Tint, alpha: number];
const DARK: Color = [...INK, 1];
const FAINT: Color = [...INK, 0.6];

type Setting = Parameters<text.TextSet['write']>[2];

/** The labels, in rows: the page's own, then each colleague's. */
const PAGE = [
  'title',
  'count',
  'of',
  'note',
  'button',
  'clock',
  'bubble',
  'h0',
  'h6',
  'h12',
  'h18',
  'h24',
] as const;
type PageLabel = (typeof PAGE)[number];
const EACH = 3;

export interface Words {
  readonly title: string;
  readonly count: string;
  readonly note: string;
  readonly button: string;
  readonly clock: string;
  /** Each colleague's time and what they are up to, and how much they can join, from 0 to 1. */
  readonly each: readonly {
    readonly time: string;
    readonly says: string;
    readonly joins: number;
  }[];
  /** The count's bounce, 1 at rest, and the colour of a result. */
  readonly bounce: number;
  readonly tint: Tint;
  /** Where the playhead is, from 0 to 1, and how far the button is down. */
  readonly head: number;
  readonly pressed: number;
  readonly sent: boolean;
  /** What the speech bubble says, its middle and its letters' size in pixels. */
  readonly bubble: {
    readonly says: string;
    readonly at: readonly [x: number, y: number];
    readonly em: number;
  };
}

export function createLabels(root: Scope, baked: text.Baked) {
  const font = text.font(root, baked);
  const set = text.create(root, font, {
    capacity: PAGE.length + CAST.length * EACH,
    length: 40,
    place: text.screen,
    label: 'words',
  });
  const written = new Map<number, string>();
  const placed = new Map<number, string>();

  const put = (
    label: number,
    words: string,
    at: readonly [number, number],
    options: Setting,
    color: Color,
  ) => {
    const { em, wrap = 0, align } = options;
    const key = `${words}|${em.toFixed(2)}|${wrap.toFixed(1)}|${align}`;
    if (written.get(label) !== key) {
      written.set(label, key);
      set.write(label, words, options);
    }
    const spot = `${at[0].toFixed(1)}|${at[1].toFixed(1)}|${color.map((c) => c.toFixed(2)).join()}`;
    if (placed.get(label) !== spot) {
      placed.set(label, spot);
      set.labels.patch({ [label]: { position: [at[0], at[1], 0], color: [...color] } });
    }
  };
  const own = (name: PageLabel) => PAGE.indexOf(name);

  return {
    drawing: set.drawing,

    update(stage: Stage, words: Words) {
      const { scale, wide, title, count, note, button, bar, plate } = stage;
      const s = (n: number) => n * scale;
      const tint: Color = [...words.tint, 1];
      const left = { align: 'left', baseline: 'cap' } as const;
      // The headline answers the count's bounce, and breaks its lines as before
      const grown = 1 + (words.bounce - 1) * 0.3;
      put(
        own('title'),
        words.title,
        [title.x, title.y],
        {
          ...left,
          em: title.em * grown,
          wrap: title.wrap * grown,
          leading: 1.04,
          tracking: -0.03,
        },
        tint,
      );
      put(
        own('count'),
        words.count,
        [count.x, count.y],
        { align: 'left', baseline: 'alphabetic', em: count.em * words.bounce, tracking: -0.05 },
        tint,
      );
      put(
        own('of'),
        'of 9',
        [count.x + count.em * 0.7, count.y],
        { align: 'left', baseline: 'alphabetic', em: count.em * 0.24, tracking: -0.03 },
        tint,
      );
      put(
        own('note'),
        words.note,
        [note.x, note.y],
        { ...left, em: note.em, wrap: note.wrap, leading: 1.2 },
        FAINT,
      );
      put(
        own('button'),
        words.button,
        [button.x + button.width / 2, button.y + button.height / 2 + words.pressed * s(4)],
        { em: s(wide ? 18.5 : 15), align: 'center', baseline: 'middle', tracking: -0.01 },
        words.sent ? [...PAPER, 1] : DARK,
      );
      const { bubble } = words;
      put(
        own('bubble'),
        bubble.em > 1 ? bubble.says : '',
        bubble.at,
        {
          em: Math.max(1, bubble.em),
          align: 'center',
          baseline: 'middle',
        },
        DARK,
      );
      const headX = bar.x + bar.width * words.head;
      const room = s(wide ? 48 : 40);
      put(
        own('clock'),
        words.clock,
        [Math.min(Math.max(headX + s(13), bar.x), bar.x + bar.width - room * 1.6), bar.y - s(12)],
        { em: s(wide ? 15 : 13), align: 'left', baseline: 'alphabetic' },
        DARK,
      );
      (['h0', 'h6', 'h12', 'h18', 'h24'] as const).forEach((name, i) => {
        const align = i === 0 ? 'left' : i === 4 ? 'right' : 'center';
        put(
          own(name),
          String(i * 6).padStart(2, '0'),
          [bar.x + (bar.width * i) / 4, bar.y + bar.height + s(7)],
          { em: s(wide ? 11 : 9), align, baseline: 'cap' },
          FAINT,
        );
      });
      CAST.forEach(({ city, code }, i) => {
        const pane = stage.panes[i]!;
        const { time, says, joins } = words.each[i]!;
        const color: Tint = joins > 0.5 ? INK : PAPER;
        const label = PAGE.length + i * EACH;
        const pad = s(wide ? 13 : 8);
        const foot = pane.y + pane.height;
        const line = { align: 'left', baseline: 'middle' } as const;
        put(
          label,
          `${city}  ${time}`,
          [pane.x + pad, foot - plate * (wide ? 0.5 : 0.69)],
          { ...line, em: s(wide ? 16.5 : 11.5) },
          [...color, 1],
        );
        put(
          label + 1,
          says,
          wide
            ? [pane.x + pane.width - pad, foot - plate / 2]
            : [pane.x + pad, foot - plate * 0.29],
          wide ? { ...line, em: s(13.5), align: 'right' } : { ...line, em: s(10) },
          [...color, 0.88],
        );
        put(
          label + 2,
          wide ? city : code,
          [bar.x - s(wide ? 10 : 4), bar.y + ((i + 0.5) / CAST.length) * bar.height],
          { em: s(wide ? 10.5 : 8.5), align: 'right', baseline: 'middle' },
          [...INK, 0.75],
        );
      });
    },
  };
}
