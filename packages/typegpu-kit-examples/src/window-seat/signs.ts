import { passes, targets, text, type Font, type Frame } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import { WINDOWS } from './atmosphere.ts';
import { PLAQUE, SIGN_WIDTH, STRIP } from './shape.ts';
import { OFFERS } from './views.ts';

/** The sheet the cabin's lettering is printed on, in texels: the strip's line, then six plaques. */
const SHEET = { width: 2048, height: 640, line: 2048 * ((STRIP.half * 2) / SIGN_WIDTH) };
const CARD = {
  width: SHEET.width / 3,
  height: (SHEET.width / 3) * (PLAQUE.half.y / PLAQUE.half.x),
};
const TOP = SHEET.line + 6;
const ROWS = SHEET.height - TOP;
/** Shrinks the cards so two rows of three fit under the line. */
const FIT = Math.min(1, ROWS / 2 / CARD.height);

const WHITE = [1, 0, 0, 1] as const;
const AMBER = [0, 1, 0, 1] as const;

/** Upper left corner of a window's plaque on the sheet. */
const cornerOf = (index: number) => ({
  x: (index % 3) * CARD.width,
  y: TOP + Math.floor(index / 3) * CARD.height * FIT,
});

export type SignPainter = ReturnType<typeof createSigns>;

/** Prints the strip's line and the plaques into a sheet the cabin reads, when a word changes. */
export function createSigns(root: TgpuRoot, font: Font) {
  const sheet = targets.create(
    root,
    { width: SHEET.width, height: SHEET.height },
    { ink: { format: 'rgba8unorm', sampled: true } },
  );
  const linear = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const line = text.create(root, font, { capacity: 1, length: 48, place: text.screen });
  const cards = text.create(root, font, { capacity: WINDOWS * 2, length: 8, place: text.screen });
  const pass = passes.create(root, { color: sheet.ink });
  pass.add(line.drawing, cards.drawing);

  OFFERS.forEach((offer, i) => {
    const { x, y } = cornerOf(i);
    const middle = y + CARD.height * FIT * 0.5;
    cards.write(i * 2, offer.seat, {
      em: 138 * FIT,
      align: 'left',
      baseline: 'middle',
      tracking: -0.02,
    });
    cards.labels.patch({
      [i * 2]: { position: [x + 40, middle, 0], color: WHITE },
      [i * 2 + 1]: { position: [x + CARD.width - 40, middle, 0], color: AMBER },
    });
  });
  line.labels.patch({ 0: { position: [SHEET.width / 2, SHEET.line / 2, 0], color: WHITE } });

  const shown: string[] = [];
  let words = '';
  let stale = true;

  /** The ink round `at`, over `wide` of the sheet, since far lettering is finer than a pixel. */
  const blurred = (at: d.v2f, wide: d.v2f) => {
    'use gpu';
    let ink = d.vec2f();
    for (let i = d.i32(0); i < 9; i++) {
      const tap = d.vec2f(d.f32(i % 3), std.floor(d.f32(i) / 3)) - 1;
      ink += std.textureSampleLevel(sheet.ink.$, linear.$, at + (tap * wide) / 3, 0).xy;
    }
    return ink / 9;
  };

  return {
    /** The sheet, for the pipeline that reads `header` and `plaque`. */
    ink: sheet.ink,
    say(message: string) {
      if (message === words) return;
      words = message;
      line.write(0, message, { em: 78, baseline: 'middle', tracking: 0.05 });
      stale = true;
    },
    price(index: number, label: string) {
      if (shown[index] === label) return;
      shown[index] = label;
      cards.write(index * 2 + 1, label, { em: 102 * FIT, align: 'right', baseline: 'middle' });
      stale = true;
    },
    record(frame: Frame) {
      if (!stale) return;
      stale = false;
      pass.record(frame);
    },

    header: (uv: d.v2f, wide: number) => {
      'use gpu';
      const scale = d.vec2f(1, SHEET.line / SHEET.height);
      const at = d.vec2f(uv.x, std.clamp(uv.y, 0, 1)) * scale;
      return blurred(at, wide * scale * d.vec2f(1, SHEET.width / SHEET.line)).x;
    },
    plaque: (index: number, uv: d.v2f, wide: number) => {
      'use gpu';
      const size = d.vec2f(SHEET.width, SHEET.height);
      const card = d.vec2f(CARD.width, CARD.height * FIT);
      const corner = d.vec2f(d.f32(index % 3) * card.x, TOP + std.floor(d.f32(index) / 3) * card.y);
      const step = wide * card.x * d.vec2f(1, FIT);
      return blurred((corner + std.saturate(uv) * card) / size, step / size);
    },
  };
}
