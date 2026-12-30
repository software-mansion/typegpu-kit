// Every word on the page, in the kit's font. A label is laid out again only when it changes

import { text, type Scope } from '@typegpu/kit';
import { CAST } from './cast.ts';
import type { Stage } from './stage.ts';

type Tint = readonly [number, number, number, number];
const INK: Tint = [0.114, 0.106, 0.137, 1];
const PAPER: Tint = [0.957, 0.937, 0.894, 1];
const FAINT: Tint = [0.114, 0.106, 0.137, 0.55];

type Setting = Parameters<text.TextSet['write']>[2];

/** The labels, in rows: the page's own, then each colleague's. */
const PAGE = [
  'title',
  'count',
  'of',
  'note',
  'button',
  'clock',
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
  readonly tint: readonly [number, number, number];
  /** Where the playhead is, from 0 to 1, and how far the button is down. */
  readonly head: number;
  readonly pressed: number;
  readonly sent: boolean;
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
    color: Tint,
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
      const tint: Tint = [...words.tint, 1];
      const left = { align: 'left', baseline: 'cap' } as const;
      put(
        own('title'),
        words.title,
        [title.x, title.y],
        { ...left, em: title.em, wrap: title.wrap, leading: 1.04, tracking: -0.03 },
        INK,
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
        words.sent ? PAPER : INK,
      );
      const headX = bar.x + bar.width * words.head;
      const room = s(wide ? 48 : 40);
      put(
        own('clock'),
        words.clock,
        [Math.min(Math.max(headX + s(13), bar.x), bar.x + bar.width - room * 1.6), bar.y - s(12)],
        { em: s(wide ? 15 : 13), align: 'left', baseline: 'alphabetic' },
        INK,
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
      CAST.forEach(({ city }, i) => {
        const pane = stage.panes[i]!;
        const { time, says, joins } = words.each[i]!;
        const color = INK.map((c, k) => PAPER[k]! + (c - PAPER[k]!) * joins) as unknown as Tint;
        const label = PAGE.length + i * EACH;
        const pad = s(wide ? 12 : 8);
        if (wide) {
          const y = pane.y + pane.height - plate / 2;
          put(
            label,
            `${city}  ${time}`,
            [pane.x + pad, y],
            { em: s(14.5), align: 'left', baseline: 'middle' },
            color,
          );
          put(
            label + 1,
            says,
            [pane.x + pane.width - pad, y],
            { em: s(12.5), align: 'right', baseline: 'middle' },
            [color[0], color[1], color[2], 0.82],
          );
          put(
            label + 2,
            city,
            [bar.x - s(10), bar.y + ((i + 0.5) / CAST.length) * bar.height],
            { em: s(10), align: 'right', baseline: 'middle' },
            FAINT,
          );
        } else {
          put(
            label,
            city,
            [pane.x + pad, pane.y + pane.height - plate * 0.7],
            { em: s(12), align: 'left', baseline: 'middle' },
            color,
          );
          put(
            label + 1,
            time,
            [pane.x + pad, pane.y + pane.height - plate * 0.28],
            { em: s(10.5), align: 'left', baseline: 'middle' },
            [color[0], color[1], color[2], 0.8],
          );
          put(label + 2, '', [0, 0], { em: s(9) }, FAINT);
        }
      });
    },
  };
}
