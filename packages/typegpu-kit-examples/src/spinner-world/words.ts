import { passes, text, type Font } from '@typegpu/kit';
import { d, std, type TgpuRoot, type TgpuUniform } from 'typegpu';

/**
 * Where words stand: the spinner's size against its first and its middle above the picture's, how
 * bright they are, and how much of the caption shows.
 */
export const Page = d.struct({ size: d.f32, middle: d.f32, light: d.f32, caption: d.f32 });

/** Characters a line holds. */
const LENGTH = 32;
/** The word's height and place under the ring, in half pictures. */
const EM = 0.062;
const BELOW = -0.345;
const CAPTION_AT = -0.86;
const [WORD, CAPTION] = [0, 1];

/** The word under a spinner, which grows and leaves the picture with it. */
export function createWords(root: TgpuRoot, font: Font, page: TgpuUniform<typeof Page>) {
  const words = text.create(root, font, {
    capacity: 2,
    length: LENGTH,
    place: (position, offset, glyph) => {
      'use gpu';
      const region = passes.viewport.$;
      const wide = region.size.x / region.size.y;
      let at = d.vec2f(position.xy + offset);
      if (glyph.label === WORD) {
        at = at * page.$.size + d.vec2f(0, page.$.middle);
      }
      return d.vec4f(at.x / wide, at.y, 0, 1);
    },
    shade: (fragment) => {
      'use gpu';
      const share = std.select(page.$.caption, page.$.light, fragment.label === WORD);
      const cover = std.saturate(fragment.distance + 0.5) * share;
      // The caption stands on whatever is behind it, so it darkens that a little
      const shade = std.saturate(fragment.distance / 5 + 0.8) * 0.5 * share;
      const under = std.select(shade, 0, fragment.label === WORD);
      return d.vec4f(fragment.color.xyz * cover, std.max(cover, under));
    },
  });
  words.labels.patch({
    [WORD]: { position: [0, BELOW, 0], color: [0.5, 0.52, 0.56, 1] },
    [CAPTION]: { position: [0, CAPTION_AT, 0], color: [1, 1, 1, 1] },
  });
  let shown = -1;
  return {
    drawing: words.drawing,
    /** Says that it loads, and on which day once there is one to say. */
    say(days: number) {
      if (days === shown) return;
      shown = days;
      const line = days < 1 ? 'Loading…' : `Loading… day ${days.toLocaleString('en')}`;
      words.write(WORD, line, { em: EM });
      words.write(CAPTION, line, { em: EM });
    },
  };
}
