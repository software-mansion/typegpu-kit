import { passes, targets, text, type Baked, type Frame } from '@typegpu/kit';
import type { TgpuCommandEncoder, TgpuRoot } from 'typegpu';

/** Pixels of the page the duvet's patches and the wall read their words from. */
const PAGE = { width: 640, height: 640 };
const PATCH = 248;
/** Where each row starts and ends, as shares of the page's height. */
export const ROWS_OF_PAGE = {
  snooze: [0, PATCH / PAGE.height],
  stop: [PATCH / PAGE.height, (2 * PATCH) / PAGE.height],
  label: [(2 * PATCH + 8) / PAGE.height, (2 * PATCH + 8 + 102.4) / PAGE.height],
} as const;

/** What the wall calls the morning, a snooze later each time. */
const MORNINGS = [
  'Monday',
  'still Monday',
  'very much Monday',
  'Monday, technically',
  'Monday, regrettably',
  'Monday, somehow',
  'who invented Monday',
  'nearly Tuesday',
];

export type Page = ReturnType<typeof createPage>;

/** The words of the app, drawn into a texture when they change. */
export function createPage(root: TgpuRoot, baked: Baked) {
  const page = targets.create(root, PAGE, { ink: { format: 'rgba8unorm', sampled: true } });
  const font = text.font(root, baked);
  const words = text.create(root, font, { capacity: 3, length: 24, place: text.screen });
  const paint = passes.create(root, { color: page.ink });
  paint.add(words.drawing);
  words.write(0, 'Snooze', { em: 150, baseline: 'middle' });
  words.write(1, 'Stop', { em: 150, baseline: 'middle' });
  const middle = PAGE.width / 2;
  words.labels.patch({
    0: { position: [middle, PATCH * 0.5, 0.5], color: [1, 1, 1, 1] },
    1: { position: [middle, PATCH * 1.5, 0.5], color: [1, 1, 1, 1] },
    2: {
      position: [middle, ((ROWS_OF_PAGE.label[0] + ROWS_OF_PAGE.label[1]) / 2) * PAGE.height, 0.5],
      color: [1, 1, 1, 1],
    },
  });
  let shown = -1;

  return {
    ink: page.ink,
    /** Names the morning after `snoozes`. */
    record(frame: Frame | TgpuCommandEncoder, snoozes: number) {
      if (snoozes === shown) return;
      shown = snoozes;
      const name = MORNINGS[Math.min(snoozes, MORNINGS.length - 1)];
      words.write(2, name, { em: Math.min(78, 1150 / name.length) });
      paint.record(frame);
    },
  };
}
