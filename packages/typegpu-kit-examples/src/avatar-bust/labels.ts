// The wall's words: who is here, what they are up to, and how many of them are watching you

import { text, type Font, type Scope } from '@typegpu/kit';
import { RING } from './bust.ts';
import type { Layout } from './layout.ts';

const LENGTH = 34;
/** Points per em of the presence line, against the name's. */
const SMALL = 0.84;

/** Labels: a title, its line, then a name and a presence line for each member. */
export function createLabels(
  root: Scope,
  font: Font,
  names: readonly string[],
  /** The inks of names and of the lines under them. */
  colors: () => { readonly type: readonly number[]; readonly soft: readonly number[] },
) {
  const set = text.create(root, font, {
    capacity: 2 + names.length * 2,
    length: LENGTH,
    place: text.screen,
    label: 'names',
  });
  const written: string[] = [];
  const write = (label: number, words: string, em: number, align: 'left' | 'center') => {
    const key = `${words} ${em}`;
    if (written[label] === key) return;
    written[label] = key;
    set.write(label, em > 0 ? words : '', { em: em || 1, align, baseline: 'cap' });
  };
  const at = (label: number, x: number, y: number, color: readonly number[]) => {
    set.labels.patch({
      [label]: { position: [x, y, 0], color: [color[0]!, color[1]!, color[2]!, 1] },
    });
  };

  return {
    drawing: set.drawing,

    /** Moves every label to its place on the wall. */
    place(layout: Layout, pixelRatio: number) {
      const { header, spots, type, unit } = layout;
      const shown = type > 0;
      const { type: ink, soft } = colors();
      at(0, header.x, header.y, ink);
      at(1, header.x, header.y + header.em * 1.2 * pixelRatio, soft);
      write(0, 'The Marbles', shown ? header.em : 0, 'left');
      spots.forEach((spot, i) => {
        const y = spot.y + unit * RING + type * 1.05 * pixelRatio;
        at(2 + i * 2, spot.x, y, ink);
        at(3 + i * 2, spot.x, y + type * 1.24 * pixelRatio, soft);
        write(2 + i * 2, names[i]!, type, 'center');
      });
    },

    /** Writes the header's line and each member's presence, where they changed. */
    say(layout: Layout, line: string, presence: readonly string[]) {
      const { type, header } = layout;
      write(1, line, type > 0 ? header.em * 0.6 : 0, 'left');
      presence.forEach((words, i) => write(3 + i * 2, words, type * SMALL, 'center'));
    },
  };
}
