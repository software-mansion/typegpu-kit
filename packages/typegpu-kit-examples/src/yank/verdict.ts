// The verdict: how many still stand and how fast the hand was, lettered large on the backdrop, where
// the shadows fall across it

import { mipmaps, passes, targets, text, type Font, type Frame } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import type { Director } from './director.ts';
import { PLAYERS } from './stage.ts';

/** The lettering's size in texels, and its lines: where each stands and how large it is. */
const SHEET = { width: 1200, height: 640 };
const LINES = [
  { y: 160, em: 380, ink: 1 },
  { y: 400, em: 118, ink: 0.95 },
  { y: 540, em: 118, ink: 0.95 },
] as const;

const Place = d.struct({
  /** Where it starts from the top left, as a share of the picture, and its width as one. */
  corner: d.vec2f,
  wide: d.f32,
  /** How much of it shows. */
  share: d.f32,
});

export function createVerdict(root: TgpuRoot, font: Font) {
  const sheet = targets.create(root, SHEET, {
    ink: { format: 'rgba8unorm', sampled: true, storage: true, mips: 5 },
  });
  const smaller = mipmaps.create(root, sheet.ink, { combine: mipmaps.mean });
  const paint = passes.create(root, { color: sheet.ink, label: 'verdict' });
  const words = text.create(root, font, {
    capacity: LINES.length,
    length: 24,
    place: text.screen,
  });
  paint.add(words.drawing);
  LINES.forEach(({ y, ink }, k) => {
    words.labels.patch({ [k]: { position: [k === 0 ? 0 : 14, y, 0.5], color: [1, 1, 1, ink] } });
  });
  const place = root.createUniform(Place);
  const smooth = root.createSampler({
    minFilter: 'linear',
    magFilter: 'linear',
    mipmapFilter: 'linear',
  });
  let shown = '';

  return {
    /** The part to share with the pass that draws the backdrop. */
    sheet: sheet.ink,

    /** The backdrop's `light` at a pixel with the letters on it, in `color`. */
    over: (light: d.v3f, pixel: d.v2f, color: d.v3f) => {
      'use gpu';
      const size = passes.viewport.$.size;
      const now = place.$;
      const wide = now.wide * size.x;
      const across =
        (pixel - now.corner * size) / d.vec2f(wide, wide * (SHEET.height / SHEET.width));
      const level = std.log2(std.max(SHEET.width / wide, 1));
      const ink = std.textureSampleLevel(sheet.ink.$, smooth.$, across, level).x;
      const inside = across.x > 0 && across.y > 0 && across.x < 1 && across.y < 1;
      return std.mix(light, color, std.select(d.f32(0), ink * now.share, inside));
    },

    /**
     * What there is to say now, its lines parted by `|`: what the idle hand is about to do, then the
     * speed while the coin still spins, then how many of the things are `standing`.
     */
    says(director: Director, standing: number, best: number) {
      const { phase, mine, clumsy } = director;
      if (!mine && (phase === 'tug' || phase === 'whip')) {
        return clumsy ? 'Slow|and everything|comes along' : 'Yank|the wallpaper,|not the icons';
      }
      if (phase !== 'after') return undefined;
      const fast = director.speed.toFixed(1);
      if (director.waiting) return `${fast}|metres a second|wait for it…`;
      const last = mine ? `best ${Math.max(best, standing)}/${PLAYERS}` : 'your turn';
      return `${standing}/${PLAYERS}|still standing|${last}`;
    },
    /** Letters `next`, as `says` gives it, when it changes. */
    record(frame: Frame, next: string) {
      if (next === shown) return;
      shown = next;
      next
        .split('|')
        .forEach((line, k) =>
          words.write(k, line, { em: LINES[k]!.em, align: 'left', baseline: 'middle' }),
        );
      paint.record(frame);
      const pass = frame.encoder.beginComputePass();
      smaller.record(pass);
      pass.end();
    },
    /** Shows `share` of its ink, in a picture that is `tall` from 0 to 1. */
    show(share: number, tall: number) {
      place.write({
        corner: d.vec2f(0.055 + 0.025 * tall, 0.1 - 0.02 * tall),
        wide: 0.3 + 0.35 * tall,
        share,
      });
    },
  };
}

export type Verdict = ReturnType<typeof createVerdict>;
