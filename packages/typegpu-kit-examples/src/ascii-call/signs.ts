// The call's words that are not anybody's body: names on tiles, the title, the time and captions

import { text, type Font, type Scope } from '@typegpu/kit';
import { d, type TgpuUniform } from 'typegpu';
import { CAST, PAGE, type Rgb } from './cast.ts';
import { onPage, type Page } from './page.ts';

const LENGTH = 48;

/** Labels that write and move only when they change. */
function labels(set: text.TextSet) {
  const written: string[] = [];
  const widths: number[] = [];
  return {
    set,
    /** Writes `words` at `x`, `y` in pixels, `em` pixels large, and returns their width. */
    write(
      label: number,
      words: string,
      at: readonly [number, number, number],
      em: number,
      color: Rgb,
      align: 'left' | 'center' | 'right' = 'left',
    ) {
      const size = Math.max(Math.round(em * 4) / 4, 1);
      const key = `${words} ${size} ${align}`;
      if (written[label] !== key) {
        written[label] = key;
        widths[label] = set.write(label, words, {
          em: size,
          align,
          baseline: 'alphabetic',
          tracking: -0.01,
        }).width;
      }
      const place = `${at.join()} ${color.join()}`;
      if (written[label + 100] !== place) {
        written[label + 100] = place;
        set.labels.patch({ [label]: { position: [...at], color: [...color, 1] } });
      }
      return widths[label]!;
    },
  };
}

export function createSigns(root: Scope, font: Font, page: TgpuUniform<typeof Page>) {
  const clip = onPage(page);
  const tags = labels(
    text.create(root, font, {
      capacity: CAST.length + 1,
      length: 28,
      place: (position, offset) => {
        'use gpu';
        return clip(d.vec3f(position.x + offset.x, position.y - offset.y, position.z));
      },
      label: 'tags',
    }),
  );
  const over = labels(
    text.create(root, font, {
      capacity: 4,
      length: LENGTH,
      place: (position, offset) => {
        'use gpu';
        const at = (d.vec2f(position.x + offset.x, position.y - offset.y) / page.$.size) * 2 - 1;
        return d.vec4f(at.x, -at.y, 0, 1);
      },
      label: 'captions',
    }),
  );
  return {
    drawings: [tags.set.drawing, over.set.drawing] as const,
    tag: tags.write,
    over: over.write,
    soft: PAGE.soft,
  };
}
