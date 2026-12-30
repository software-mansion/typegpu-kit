import { passes, targets, text, type Font, type Frame } from '@typegpu/kit';
import type { TgpuRoot } from 'typegpu';

/** The sign's texture. It stands `width / height` times as wide as high. */
export const SIGN = { width: 1024, height: 256 };
const TIME = { em: 262, x: SIGN.width / 2, y: 246 };
/** The word stands clear of the time's first digit. */
const WORD = { em: 66, y: 246, clear: { short: 270, long: 346 } };

/** The minutes and what they make of an egg, drawn again only when they change. */
export function createSign(root: TgpuRoot, font: Font) {
  const page = targets.create(root, SIGN, { ink: { format: 'rgba8unorm', sampled: true } });
  const tags = text.create(root, font, { capacity: 2, length: 12, place: text.screen });
  const paint = passes.create(root, { color: page.ink });
  paint.add(tags.drawing);
  let shown = '';

  return {
    ink: page.ink.output,
    record(frame: Frame, time: string, word: string) {
      if (shown === time + word) return;
      shown = time + word;
      tags.write(0, time, { em: TIME.em, baseline: 'alphabetic', tracking: -0.045 });
      tags.write(1, word, { em: WORD.em, align: 'right', baseline: 'alphabetic', tracking: -0.02 });
      const long = time.length > 4;
      const x = TIME.x + (long ? 48 : 0);
      tags.labels.patch({
        0: { position: [x, TIME.y, 0.5], color: [1, 1, 1, 1] },
        1: {
          position: [x - (long ? WORD.clear.long : WORD.clear.short), WORD.y, 0.5],
          color: [1, 1, 1, 1],
        },
      });
      paint.record(frame);
    },
  };
}
